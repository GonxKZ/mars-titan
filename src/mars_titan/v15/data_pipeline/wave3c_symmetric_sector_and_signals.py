"""Wave 3C 100%-`INV-85-R2`-Symmetric Sector/Company-Type/Peer Graph, `Sym-ChA-v2`,
Waked `Base51 charts[N, 8]`, `O(N*K)` LOO Relational Signals (`A16/A17/A18`), and
Strict Multi-Era Calendar & `T2-AUD-01` DS1 Step-Ratio Cap.

Brand-new standalone module in coordinator `scratch/` (ZERO edits to `src/`, `tests/`,
`native/`, or any Wave 3B file; ZERO top-level `torch` import; strict IEEE-754 FP64 internal
math -> FP32 sanitized outputs; `0-ULP` OFF pass-through; `O(N * W^2 + N * G + D * N log N)`
complexity with deterministic `O(N log N)` Blom mergesort midranks and ZERO `[N, N]` matrices,
scaling cleanly to `N = 15,000`; zero host syncs; double-`where` `0*NaN` safe; fail-closed Mode-B
`< 19723`, Discovery `<= 18627`, Reserve `13149..14609`, and `INV-85-R2` survivorship seals).

Synthesizes `#688` (`signal-snr-lab`), `#690` (`carbon-sector-graph`), `#693`
(`carbon-doctoral-critic`), `#694` (Astra Team #2), `#698` (`T2-AUD-01..07`), and `#702` §1:
1. Fail-closed `INV-85-R2` hard-ban assertions blocking `QuantMind` CSR (`cov_ratio=0.5849,
   AUC=0.7618`), static GICS/SIC, raw `AMEX`, quarantined `US/CN intraday_10tf_v2`,
   `price_raw/close_adj`, and `scaler_train.json`.
2. Strict multi-era UTC calendar allowlist segmenter (`[10957, 13148]` + `[14610, 17149]`,
   ZERO `2006-2009` Reserve `13149..14609`, `>= 2d` `H_O2O` purge gap between `cal_stage2
   [17157, 17335]` and `cal_rl [17338, 17521]` [`T58-NEON-04`], `segment(origin) ==
   segment(entry) == segment(maturity)`, `is_segment_start = (raw_gap > 30)` reset flag) plus
   `T2-AUD-01` stratified per-epoch DS1 subsampling (`<= n_ds2`) & chunk interleaving.
3. `SCR-V15` 100%-`INV-85-R2`-symmetric latent sectors (`8`-dim causal lagged-`t-1` WLS
   macro-commodity-curve-factor betas `B_macro_{t-1}` + `HIST`-style macro-pre-residualized
   Dual-Gram `63x63` Marchenko-Pastur peer loadings `U_rmt_{t-1}` with `8x8` Procrustes
   continuity + `K=16` soft/hard cluster simplex `P_{t-1}`), `10`-dim continuous Company-Type
   vector `C_{i,t-1}` (ETF/ADR/duration/cyclicality/protected `Ref-500` liquidity tier — NEVER
   `log(ADV)` as market-cap proxy!), and native `F1..F5` hooks (`exposures_6/12`,
   `rmt_loadings_5`, `SO(2)` `sector_key`, zero-sync `CS-SSA` landmarks `L_2..L_12`).
4. `Sym-ChA-v2` (`+14` orthogonal pure-OHLCV signals incl. `sym_r_id_5d`, `sym_cmf_5d`,
   `sym_pk_vs_rv_5d`, `sym_gk_vs_c2c_21d`, `sym_signed_semivar_21d`, rebase-invariant centered
   FFD `d=0.35`, `sym_np_vr_log_5d`, `sym_np_kaufman_eff_10d`, `sym_np_spec_entropy_32d`),
   waking dead `Base51 charts[N, 8]` with 8-dim causal denoised candle geometry
   (`mod_mask[:, 4] = 1`), and size-residualized `sym_amihud_21d_log` (`AUC=0.6988` fix) with
   tie-safe full-`N` Blom Rank-Gauss (avoiding `-3.0235` `Top-500` tail tie wall).
5. `O(N*K)` zero-self-bleed LOO relational signals (`A16` `rel_peer_resid_rev_5d`, `A17`
   `rel_bellwether_lead_1d`, `rel_peer_mom_5d`, `rel_peer_mom_21d`, `rel_disp_gated_rev_1d`,
   `rel_asymmetric_rect_rmt_lead_1d`, and `A18` FP64 sliding depth-2 signed Levy area vs group
   leaders with `T2-AUD-05` fixed `(U, V)` decrement & `raw_gap > 30` reset) plus `+2` `0`-XOR
   Channel-B cluster-contagion risk features.
"""

from __future__ import annotations

import math
import re
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from mars_titan.v15.data_pipeline.symmetric_ohlcv_3channel_and_inv85 import (
    DEV_END_EPOCH_DAY,
    MODE_B_EPOCH_DAY,
    INV85Config,
    SurvivorshipMissingnessLeakError,
    blom_rank_gauss_1d,
    blom_rank_gauss_protected_reference_1d,
)
from mars_titan.v15.data_pipeline.symmetric_ohlcv_3channel_and_inv85 import (
    assert_zero_survivorship_missingness_leak as _base_assert_zero_survivorship_missingness_leak,
)

# ---------------------------------------------------------------------------
# Canonical Calendar Constants (`#694`, `#698`, `T58-NEON-04`, `#702`)
# ---------------------------------------------------------------------------

DS1_MAX_EPOCH_DAY: int = 10956  # 1999-12-31 UTC (strictly pre-2000 DS1 archive)
MODERN_EARLY_START_DAY: int = 10957  # 2000-01-01 UTC
MODERN_EARLY_END_DAY: int = 13148  # 2005-12-31 UTC
RESERVE_2006_2009_START_DAY: int = 13149  # 2006-01-01 UTC (STRICTLY FORBIDDEN IN DISCOVERY)
RESERVE_2006_2009_END_DAY: int = 14609  # 2009-12-31 UTC (STRICTLY FORBIDDEN IN DISCOVERY)
MODERN_RECENT_START_DAY: int = 14610  # 2010-01-01 UTC
MODERN_RECENT_END_DAY: int = 17149  # 2016-12-14 UTC (EXACT cutoff; 17166 invades cal_stage2!)
CAL_STAGE2_START_DAY: int = 17157  # 2016-12-22 UTC
CAL_STAGE2_END_DAY: int = 17335  # 2017-06-18 UTC (3d gap -> >=2d H_O2O purge before cal_rl!)
CAL_RL_START_DAY: int = 17338  # 2017-06-21 UTC
CAL_RL_END_DAY: int = 17521  # 2017-12-21 UTC
DEV_START_DAY: int = 17533  # 2018-01-02 UTC
DEV_END_DAY: int = DEV_END_EPOCH_DAY  # 18627 = 2020-12-31 UTC

# ---------------------------------------------------------------------------
# Canonical Feature Schemas
# ---------------------------------------------------------------------------

MACRO_FACTOR_NAMES: tuple[str, ...] = (
    "f_mkt_ew_adv",
    "f_rate_duration_neg_dgs10",
    "f_curve_slope_t10y2y",
    "f_credit_neg_hy_oas",
    "f_energy_wti",
    "f_metals_gold_copper",
    "f_size_smb_orth",
    "f_value_hml_orth",
)

COMPANY_TYPE_10_NAMES: tuple[str, ...] = (
    "ct_factor_r2_63d",
    "ct_overnight_var_share_63d",
    "ct_signed_mkt_beta_63d",
    "ct_size_liq_ref500_z",  # Strictly liquidity/execution tier (NEVER market-cap proxy!)
    "ct_idio_vol_level_63d",
    "ct_rate_duration_sens",
    "ct_credit_cyclicality",
    "ct_drawdown_value_proxy_252d",
    "ct_jump_bipower_share_63d",
    "ct_listing_seasoning",
)

SYM_CHA_V2_EXTRA_NAMES: tuple[str, ...] = (
    "sym_oc_minus_mkt_oc_vol",
    "sym_r_id_5d",
    "sym_cmf_5d",
    "sym_pk_vs_rv_5d",
    "sym_gk_vs_c2c_21d",
    "sym_signed_semivar_21d",
    "sym_vol_surp_x_r1_5d",
    "sym_idio_rev5_x_amihud21",
    "sym_clv1_x_noise_er10",
    "sym_ffd_centered_035_64",
    "sym_on_id_spread_21d",
    "sym_np_vr_log_5d",
    "sym_np_kaufman_eff_10d",
    "sym_np_spec_entropy_32d",
)

CHARTS_GEOM_8_NAMES: tuple[str, ...] = (
    "last_body_ratio",
    "mean_body_ratio",
    "last_wick_asymmetry",
    "mean_wick_asymmetry",
    "marubozu_doji_entropy",
    "volume_price_divergence",
    "causal_trend_slope_norm",
    "causal_trend_curvature_norm",
)

REL_CHA_CORE_NAMES: tuple[str, ...] = (
    "rel_peer_resid_rev_5d",  # A16
    "rel_bellwether_lead_1d",  # A17
    "rel_peer_mom_5d",
    "rel_peer_mom_21d",
    "rel_disp_gated_rev_1d",
    "rel_asymmetric_rect_rmt_lead_1d",
)

REL_CHA_A18_NAME: str = "rel_levy_leader_area_21d"  # A18 (T2-AUD-05 fixed)

REL_CHA_ALL_NAMES: tuple[str, ...] = REL_CHA_CORE_NAMES + (REL_CHA_A18_NAME,)

REL_CHB_CONTAGION_NAMES: tuple[str, ...] = (
    "chb_cluster_dispersion_shock",
    "chb_factor_r2_x_sys_vol",
)

# Fail-closed banned source patterns applied after delimiter normalization (`[^a-z0-9]+ -> '_'`)
BANNED_SURVIVORSHIP_PATTERNS: tuple[tuple[str, str], ...] = (
    ("quantmind_v15_dual_mask_csr", "QUANTMIND_CSR_HARD_VETO_COV_05849_AUC_07618"),
    ("quantmind_csr", "QUANTMIND_CSR_HARD_VETO_COV_05849_AUC_07618"),
    ("quantmind", "QUANTMIND_CSR_HARD_VETO_COV_05849_AUC_07618"),
    ("raw_qm", "QUANTMIND_CSR_HARD_VETO_COV_05849_AUC_07618"),
    ("z_qm", "QUANTMIND_CSR_HARD_VETO_COV_05849_AUC_07618"),
    ("us_sector_taxonomy_4213", "STATIC_SURVIVOR_SECTOR_ORACLE_AUC_100"),
    ("cn_sector_taxonomy_810", "STATIC_SURVIVOR_SECTOR_ORACLE_AUC_100"),
    ("sector_taxonomy", "STATIC_SURVIVOR_SECTOR_ORACLE_AUC_100"),
    ("static_gics", "STATIC_GICS_NON_PIT_SURVIVORSHIP_BANNED"),
    ("static_sic", "STATIC_SIC_NON_PIT_SURVIVORSHIP_BANNED"),
    ("company_tickers", "SEC_CURRENT_SNAPSHOT_TICKER_RECYCLING_BANNED"),
    ("etf_fund_other", "DELISTED_FALLBACK_SECTOR11_ORACLE_BANNED"),
    ("intraday_10tf_v2", "P0_SURV_1_QUARANTINED_INTRADAY_10TF_V2"),
    ("intraday_traj_v2", "P0_SURV_1_QUARANTINED_INTRADAY_TRAJ_V2"),
    ("rescued_fp32", "QUARANTINED_RESCUED_FP32_SURVIVORSHIP_ARTIFACT_BANNED"),
    ("us_2000_2023_rescued", "QUARANTINED_RESCUED_ARTIFACT_BANNED"),
    ("cn_2006_2023_rescued", "QUARANTINED_RESCUED_ARTIFACT_BANNED"),
    ("price_raw", "PRICE_RAW_SPLIT_SURVIVORSHIP_RATIO_BANNED"),
    ("close_adj_over_price_raw", "PRICE_RAW_SPLIT_SURVIVORSHIP_RATIO_BANNED"),
    ("scaler_train", "PRECOMPUTED_SCALER_TRAIN_JSON_BANNED"),
    ("v14_fund_compact", "V14_ZERO_PADDED_DELISTED_FUNDAMENTALS_BANNED"),
    ("fund_compact", "V14_ZERO_PADDED_DELISTED_FUNDAMENTALS_BANNED"),
    ("exchange_amex", "AMEX_100PCT_DELISTED_SURVIVORSHIP_TRAP"),
    ("is_amex", "AMEX_100PCT_DELISTED_SURVIVORSHIP_TRAP"),
    ("amex_dummy", "AMEX_100PCT_DELISTED_SURVIVORSHIP_TRAP"),
    ("log_adv_mcap_proxy", "BANNED_LOG_ADV_AS_MARKET_CAP_PROXY"),
    ("mode_b", "MODE_B_SEALED_SOURCE_BANNED"),
    ("binance_um_funding_per_symbol", "CRYPTO_20SYM_SURVIVOR_FUNDING_BANNED"),
    ("funding_per_symbol", "CRYPTO_20SYM_SURVIVOR_FUNDING_BANNED"),
)

# Exact normalized token hard-bans (avoids substring false positives like "basic" on "sic")
_BANNED_SURVIVORSHIP_TOKENS: tuple[tuple[str, str], ...] = (
    ("amex", "AMEX_100PCT_DELISTED_SURVIVORSHIP_TRAP"),
    ("gics", "STATIC_GICS_NON_PIT_SURVIVORSHIP_BANNED"),
    ("sic", "STATIC_SIC_NON_PIT_SURVIVORSHIP_BANNED"),
    ("modeb", "MODE_B_SEALED_SOURCE_BANNED"),
)

__all__ = [
    "MODE_B_EPOCH_DAY",
    "DEV_END_EPOCH_DAY",
    "DS1_MAX_EPOCH_DAY",
    "MODERN_EARLY_START_DAY",
    "MODERN_EARLY_END_DAY",
    "RESERVE_2006_2009_START_DAY",
    "RESERVE_2006_2009_END_DAY",
    "MODERN_RECENT_START_DAY",
    "MODERN_RECENT_END_DAY",
    "CAL_STAGE2_START_DAY",
    "CAL_STAGE2_END_DAY",
    "CAL_RL_START_DAY",
    "CAL_RL_END_DAY",
    "DEV_START_DAY",
    "DEV_END_DAY",
    "MACRO_FACTOR_NAMES",
    "COMPANY_TYPE_10_NAMES",
    "SYM_CHA_V2_EXTRA_NAMES",
    "CHARTS_GEOM_8_NAMES",
    "REL_CHA_CORE_NAMES",
    "REL_CHA_A18_NAME",
    "REL_CHA_ALL_NAMES",
    "REL_CHB_CONTAGION_NAMES",
    "BANNED_SURVIVORSHIP_PATTERNS",
    "INV85Config",
    "SurvivorshipMissingnessLeakError",
    "assert_zero_survivorship_missingness_leak",
    "assert_no_banned_survivorship_sources",
    "CalendarSegmentSpec",
    "MultiEraCalendarConfig",
    "MultiEraCalendarPlan",
    "segment_multi_era_calendar",
    "DS1StratifiedSSLPlan",
    "plan_ds1_stratified_ssl_epoch",
    "interleave_ds1_ds2_indices",
    "blom_rank_gauss_full_n_tie_safe_1d",
    "residualize_amihud_by_size_fp64",
    "compute_centered_ffd_weights_fp64",
    "compute_loo_soft_cluster_spillover_fp64",
    "compute_zero_sync_cssa_landmarks_fp64",
    "SlidingLevyAreaFP64",
    "SCRV15Config",
    "Wave3CSignalBundleConfig",
    "Wave3CSignalBundleResult",
    "fit_spherical_prototypes_train_only",
    "Wave3CSymmetricSectorAndSignalsExtractor",
    "extract_wave3c_symmetric_sector_and_signals",
]


# ---------------------------------------------------------------------------
# 1. Fail-Closed `INV-85-R2` Hard-Ban Source Guard
# ---------------------------------------------------------------------------


def _normalize_source_id(raw_name: Any) -> str:
    """Normalize source/exchange identifiers into lowercased underscore-separated tokens."""
    return re.sub(r"[^a-z0-9]+", "_", str(raw_name).strip().lower()).strip("_")


def _check_exchange_values_for_amex(exchange_values: Sequence[str]) -> tuple[int, list[str]]:
    """Validate exchange_values sequence (rejecting scalar str/bytes & any AMEX token)."""
    if isinstance(exchange_values, (str, bytes)):
        raise TypeError("exchange_values must be a sequence of strings, not a scalar str/bytes")
    violations: list[str] = []
    checked = 0
    for ex in exchange_values:
        checked += 1
        ex_norm = _normalize_source_id(ex)
        if "amex" in ex_norm.split("_"):
            violations.append(f"exchange_value={ex!r} -> AMEX_100PCT_DELISTED_SURVIVORSHIP_TRAP")
            break
    return checked, violations


def assert_no_banned_survivorship_sources(
    source_names: Sequence[str],
    *,
    exchange_values: Sequence[str] | None = None,
    approved_source_ids: Collection[str] | None = None,
    enabled: bool = True,
) -> dict[str, Any]:
    """Fail-closed `INV-85-R2` hard-ban check rejecting poisoned survivorship sources.

    Blocks `QuantMind` CSR (`cov_ratio=0.5849, AUC=0.7618`), static GICS/SIC tables, raw
    `AMEX` exchange tags (`0%` `BASE_4213` vs `148` `DELISTED_11087`), quarantined `US/CN
    intraday_10tf_v2`, `rescued_fp32`, `price_raw/close_adj`, `scaler_train.json`, and V14
    zero-padded fundamentals. Rejects scalar `str`/`bytes` arguments (`TypeError`) and empty
    `source_names` (`W3C_SOURCE_PROVENANCE_MISSING`) when `enabled=True`. When `enabled=False`,
    acts as a `0-ULP` no-op.
    """
    if not enabled:
        return {"enabled": False, "passed": True, "checked_sources": 0, "checked_exchanges": 0}

    if isinstance(source_names, (str, bytes)):
        raise TypeError("source_names must be a sequence of strings, not a scalar str/bytes")
    src_list = list(source_names)
    if len(src_list) == 0:
        raise SurvivorshipMissingnessLeakError(
            "W3C_SOURCE_PROVENANCE_MISSING: source_names must be non-empty when enabled=True"
        )

    approved_norm: set[str] | None = None
    if approved_source_ids is not None:
        if isinstance(approved_source_ids, (str, bytes)):
            raise TypeError(
                "approved_source_ids must be a collection of strings, not a scalar str/bytes"
            )
        approved_norm = {_normalize_source_id(a) for a in approved_source_ids}

    violations: list[str] = []
    for raw_name in src_list:
        norm = _normalize_source_id(raw_name)
        if not norm:
            violations.append(f"{raw_name!r} -> EMPTY_SOURCE_IDENTIFIER")
            continue
        if re.search(r"(?:^|_)mode_?b(?:$|_|20\d\d)", norm):
            violations.append(f"{raw_name!r} -> MODE_B_SEALED_SOURCE_BANNED")
            continue
        tokens = set(norm.split("_"))
        matched = False
        for tok, code in _BANNED_SURVIVORSHIP_TOKENS:
            if tok in tokens:
                violations.append(f"{raw_name!r} -> {code}")
                matched = True
                break
        if matched:
            continue
        for pat, code in BANNED_SURVIVORSHIP_PATTERNS:
            if pat in norm:
                violations.append(f"{raw_name!r} -> {code}")
                matched = True
                break
        if matched:
            continue
        if approved_norm is not None and norm not in approved_norm:
            violations.append(f"{raw_name!r} -> UNAPPROVED_SOURCE_ID_NOT_IN_ALLOWLIST")

    checked_ex = 0
    if exchange_values is not None:
        checked_ex, ex_viol = _check_exchange_values_for_amex(exchange_values)
        violations.extend(ex_viol)

    if violations:
        raise SurvivorshipMissingnessLeakError(
            "INV85_R2_BANNED_SOURCE_VETO: " + "; ".join(violations[:12])
        )
    return {
        "enabled": True,
        "passed": True,
        "checked_sources": len(src_list),
        "checked_exchanges": checked_ex,
    }


# ---------------------------------------------------------------------------
# 2. Strict Multi-Era Calendar Segmenter & `T2-AUD-01` DS1 Step-Ratio Cap
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CalendarSegmentSpec:
    """Positive UTC epoch-day allowlist interval `[epoch_day_min, epoch_day_max]`."""

    segment_id: str
    epoch_day_min: int
    epoch_day_max: int
    role: str  # "train" | "cal_stage2" | "cal_rl" | "dev"

    def __post_init__(self) -> None:
        if int(self.epoch_day_min) > int(self.epoch_day_max):
            raise ValueError(
                f"Invalid segment {self.segment_id!r}: min={self.epoch_day_min} > "
                f"max={self.epoch_day_max}"
            )
        if int(self.epoch_day_max) >= MODE_B_EPOCH_DAY:
            raise SurvivorshipMissingnessLeakError(
                f"MODE_B_SEAL_BREACH: segment {self.segment_id!r} max={self.epoch_day_max} "
                f">= {MODE_B_EPOCH_DAY}"
            )
        if not (
            int(self.epoch_day_max) < RESERVE_2006_2009_START_DAY
            or int(self.epoch_day_min) > RESERVE_2006_2009_END_DAY
        ):
            raise SurvivorshipMissingnessLeakError(
                f"RESERVE_2006_2009_BREACH: segment {self.segment_id!r} "
                f"[{self.epoch_day_min}, {self.epoch_day_max}] overlaps sealed reserve "
                f"[{RESERVE_2006_2009_START_DAY}, {RESERVE_2006_2009_END_DAY}]"
            )

    def contains(self, day_int: int) -> bool:
        return int(self.epoch_day_min) <= int(day_int) <= int(self.epoch_day_max)


@dataclass(frozen=True)
class MultiEraCalendarConfig:
    """Strict allowlist multi-era calendar configuration (`#694`, `#698`, `T58-NEON-04`)."""

    enabled: bool = True
    policy: str = "HISTORY_SHRUNK"  # "HISTORY_RECENT" | "HISTORY_FULL" | "HISTORY_SHRUNK"
    early_mass_fraction: float = 0.20
    modern_early: CalendarSegmentSpec = field(
        default_factory=lambda: CalendarSegmentSpec(
            "modern_early", MODERN_EARLY_START_DAY, MODERN_EARLY_END_DAY, "train"
        )
    )
    modern_recent: CalendarSegmentSpec = field(
        default_factory=lambda: CalendarSegmentSpec(
            "modern_recent", MODERN_RECENT_START_DAY, MODERN_RECENT_END_DAY, "train"
        )
    )
    cal_stage2: CalendarSegmentSpec = field(
        default_factory=lambda: CalendarSegmentSpec(
            "cal_stage2", CAL_STAGE2_START_DAY, CAL_STAGE2_END_DAY, "cal_stage2"
        )
    )
    cal_rl: CalendarSegmentSpec = field(
        default_factory=lambda: CalendarSegmentSpec(
            "cal_rl", CAL_RL_START_DAY, CAL_RL_END_DAY, "cal_rl"
        )
    )
    dev: CalendarSegmentSpec = field(
        default_factory=lambda: CalendarSegmentSpec("dev", DEV_START_DAY, DEV_END_DAY, "dev")
    )
    gap_reset_days: int = 30
    min_cal_stage2_to_cal_rl_purge_days: int = 2
    max_allowed_epoch_day: int = DEV_END_EPOCH_DAY
    enforce_discovery_seal: bool = True

    def __post_init__(self) -> None:
        if self.policy not in ("HISTORY_RECENT", "HISTORY_FULL", "HISTORY_SHRUNK"):
            raise ValueError(f"Unsupported multi-era policy: {self.policy!r}")
        if not math.isfinite(float(self.early_mass_fraction)) or not (
            0.0 <= float(self.early_mass_fraction) < 1.0
        ):
            raise ValueError(
                f"early_mass_fraction must be finite in [0, 1); got {self.early_mass_fraction}"
            )
        if int(self.gap_reset_days) < 1:
            raise ValueError(f"gap_reset_days must be >= 1; got {self.gap_reset_days}")
        if int(self.min_cal_stage2_to_cal_rl_purge_days) < 2:
            raise ValueError(
                "T58-NEON-04 requires >= 2d H_O2O purge gap between cal_stage2 and cal_rl; "
                f"got {self.min_cal_stage2_to_cal_rl_purge_days}"
            )
        if int(self.max_allowed_epoch_day) >= MODE_B_EPOCH_DAY:
            raise SurvivorshipMissingnessLeakError(
                f"MODE_B_SEAL_BREACH: max_allowed_epoch_day={self.max_allowed_epoch_day}"
            )
        if int(self.max_allowed_epoch_day) > DEV_END_DAY:
            raise SurvivorshipMissingnessLeakError(
                f"DISCOVERY_SEAL_BREACH: max_allowed_epoch_day={self.max_allowed_epoch_day} > "
                f"{DEV_END_DAY}"
            )
        # Enforce canonical segment roles and unique segment IDs
        expected_roles = (
            ("modern_early", self.modern_early, "train"),
            ("modern_recent", self.modern_recent, "train"),
            ("cal_stage2", self.cal_stage2, "cal_stage2"),
            ("cal_rl", self.cal_rl, "cal_rl"),
            ("dev", self.dev, "dev"),
        )
        seen_ids: set[str] = set()
        for field_name, spec, req_role in expected_roles:
            if spec.role != req_role:
                raise SurvivorshipMissingnessLeakError(
                    f"INVALID_SEGMENT_ROLE: {field_name}.role={spec.role!r} != {req_role!r}"
                )
            if spec.segment_id in seen_ids:
                raise ValueError(f"DUPLICATE_SEGMENT_ID: {spec.segment_id!r}")
            seen_ids.add(spec.segment_id)
        # Strict chronological ordering & purge gaps across boundaries
        if self.modern_early.epoch_day_max >= self.modern_recent.epoch_day_min:
            raise ValueError("modern_early must strictly precede modern_recent")
        if int(self.modern_recent.epoch_day_max) > MODERN_RECENT_END_DAY:
            raise SurvivorshipMissingnessLeakError(
                f"CAL_STAGE2_INVASION: modern_recent.max={self.modern_recent.epoch_day_max} "
                f"> authorized cutoff {MODERN_RECENT_END_DAY}"
            )
        if self.modern_recent.epoch_day_max >= self.cal_stage2.epoch_day_min:
            raise SurvivorshipMissingnessLeakError(
                f"CAL_STAGE2_INVASION: modern_recent.max={self.modern_recent.epoch_day_max} "
                f">= cal_stage2.min={self.cal_stage2.epoch_day_min} (exact cutoff is 17149!)"
            )
        cal_gap = int(self.cal_rl.epoch_day_min) - int(self.cal_stage2.epoch_day_max)
        if cal_gap < int(self.min_cal_stage2_to_cal_rl_purge_days):
            raise SurvivorshipMissingnessLeakError(
                f"T58_NEON_04_PURGE_BREACH: cal_rl.min({self.cal_rl.epoch_day_min}) - "
                f"cal_stage2.max({self.cal_stage2.epoch_day_max}) = {cal_gap} < "
                f"{self.min_cal_stage2_to_cal_rl_purge_days}"
            )
        if self.cal_rl.epoch_day_max >= self.dev.epoch_day_min:
            raise ValueError("cal_rl must strictly precede dev")
        if self.dev.epoch_day_max > min(int(self.max_allowed_epoch_day), DEV_END_DAY):
            raise SurvivorshipMissingnessLeakError(
                f"DISCOVERY_SEAL_BREACH: dev.max={self.dev.epoch_day_max} > "
                f"{min(int(self.max_allowed_epoch_day), DEV_END_DAY)}"
            )


@dataclass(frozen=True)
class MultiEraCalendarPlan:
    """Exact segment assignments, reset triggers, maturation masks, and train weights."""

    enabled: bool
    policy: str
    session_days: np.ndarray  # [T] int64
    segment_ids: tuple[str, ...]  # len T
    roles: tuple[str, ...]  # len T ("train" | "cal_stage2" | "cal_rl" | "dev" | "excluded")
    is_segment_start: np.ndarray  # [T] bool (hard memory/rolling reset trigger!)
    example_valid_mask: np.ndarray  # [T] bool (segment(origin)==segment(entry)==segment(mat))
    train_indices: np.ndarray  # [T_tr] int64 indices into session_days (valid mature train)
    train_sample_weights: np.ndarray  # [T_tr] float64 normalized mean=1.0 weights
    cal_stage2_indices: np.ndarray  # [T_c2] int64
    cal_rl_indices: np.ndarray  # [T_crl] int64
    dev_indices: np.ndarray  # [T_dev] int64
    reserve_dropped_count: int
    purge_boundary_dropped_count: int
    early_train_mass_realized: float
    recent_train_mass_realized: float


def _validate_epoch_days_1d(
    days_like: Sequence[int] | np.ndarray, *, name: str = "session_days"
) -> np.ndarray:
    """Validate 1D integer UTC epoch days in signed int64 range BEFORE int64 casting."""
    if isinstance(days_like, np.ma.MaskedArray):
        raise SurvivorshipMissingnessLeakError(
            f"MASKED_EPOCH_DAYS_FORBIDDEN({name}): np.ma.MaskedArray cannot bypass temporal seals"
        )
    if isinstance(days_like, (str, bytes)):
        raise TypeError(f"{name} must be a 1D integer sequence, not str/bytes")
    if isinstance(days_like, np.ndarray):
        if days_like.ndim > 1:
            raise ValueError(f"{name} must be 1D; got shape {tuple(days_like.shape)}")
        if days_like.dtype.kind not in ("i", "u"):
            raise ValueError(f"{name} must be integer dtype; got dtype={days_like.dtype}")
        if days_like.size == 0:
            return np.empty((0,), dtype=np.int64)
        if days_like.dtype.kind == "u" and int(np.max(days_like)) > (1 << 63) - 1:
            raise ValueError(f"{name} contains unsigned integer exceeding int64 max")
        return days_like.astype(np.int64, copy=False).reshape(-1)
    seq = list(days_like)
    if len(seq) == 0:
        return np.empty((0,), dtype=np.int64)
    i64_min = -(1 << 63)
    i64_max = (1 << 63) - 1
    out_list: list[int] = []
    for v in seq:
        if isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer)):
            raise ValueError(f"{name} elements must be integers; got {v!r} ({type(v).__name__})")
        vi = int(v)
        if vi < i64_min or vi > i64_max:
            raise ValueError(f"{name} integer {vi} out of int64 range")
        out_list.append(vi)
    return np.asarray(out_list, dtype=np.int64)


def segment_multi_era_calendar(
    session_days: Sequence[int] | np.ndarray,
    *,
    entry_lag: int = 1,
    holding_sessions: int = 1,
    config: MultiEraCalendarConfig | None = None,
) -> MultiEraCalendarPlan:
    """Partition UTC epoch days via positive allowlists with zero reserve/boundary leakage.

    Enforces:
    - Mode-B (`>= 19723`) and Discovery (`<= max_allowed_epoch_day`) seals.
    - Exact zero inclusion of `2006-2009` Reserve (`13149..14609`).
    - Exact `segment(origin) == segment(entry) == segment(maturity)` and
      `maturity_day <= segment.epoch_day_max` for every emitted example (preventing cross-gap
      fake multi-year returns or `cal_stage2 -> cal_rl` `H_O2O` overlap!).
    - `is_segment_start[t]` set `True` on segment changes OR `raw_gap > gap_reset_days` (`30`).
    """
    cfg = config if config is not None else MultiEraCalendarConfig()
    days = _validate_epoch_days_1d(session_days, name="session_days")
    t_len = int(days.size)
    if t_len > 0:
        if np.any(np.diff(days) <= 0):
            raise ValueError("session_days must be strictly increasing UTC epoch days")
        max_d = int(np.max(days))
        if max_d >= MODE_B_EPOCH_DAY:
            raise SurvivorshipMissingnessLeakError(
                f"MODE_B_SEAL_BREACH: max session_day={max_d} >= {MODE_B_EPOCH_DAY}"
            )
        disc_cap = min(int(cfg.max_allowed_epoch_day), DEV_END_DAY)
        if max_d > disc_cap:
            raise SurvivorshipMissingnessLeakError(
                f"DISCOVERY_SEAL_BREACH: max session_day={max_d} > {disc_cap}"
            )

    if not cfg.enabled:
        if t_len > 0 and bool(
            np.any((days >= RESERVE_2006_2009_START_DAY) & (days <= RESERVE_2006_2009_END_DAY))
        ):
            raise SurvivorshipMissingnessLeakError(
                "RESERVE_2006_2009_BREACH: session_days contains sealed 2006-2009 Reserve days"
            )
        idx_all = np.arange(t_len, dtype=np.int64)
        seg_starts = np.zeros((t_len,), dtype=bool)
        if t_len > 0:
            seg_starts[0] = True
            if t_len > 1:
                seg_starts[1:] = np.diff(days) > int(cfg.gap_reset_days)
        return MultiEraCalendarPlan(
            enabled=False,
            policy="DISABLED",
            session_days=days,
            segment_ids=tuple("passthrough" for _ in range(t_len)),
            roles=tuple("passthrough" for _ in range(t_len)),
            is_segment_start=seg_starts,
            example_valid_mask=np.ones((t_len,), dtype=bool),
            train_indices=idx_all,
            train_sample_weights=np.ones((t_len,), dtype=np.float64),
            cal_stage2_indices=np.empty((0,), dtype=np.int64),
            cal_rl_indices=np.empty((0,), dtype=np.int64),
            dev_indices=np.empty((0,), dtype=np.int64),
            reserve_dropped_count=0,
            purge_boundary_dropped_count=0,
            early_train_mass_realized=0.0,
            recent_train_mass_realized=1.0 if t_len > 0 else 0.0,
        )

    if int(entry_lag) < 0 or int(holding_sessions) < 1:
        raise ValueError(
            f"entry_lag must be >= 0 and holding_sessions >= 1; "
            f"got ({entry_lag}, {holding_sessions})"
        )

    allowed_segments: list[CalendarSegmentSpec] = []
    if cfg.policy in ("HISTORY_FULL", "HISTORY_SHRUNK"):
        allowed_segments.append(cfg.modern_early)
    allowed_segments.extend([cfg.modern_recent, cfg.cal_stage2, cfg.cal_rl, cfg.dev])
    seg_by_id = {s.segment_id: s for s in allowed_segments}

    seg_ids: list[str] = []
    roles: list[str] = []
    reserve_dropped = 0
    for d_val in days.tolist():
        d_i = int(d_val)
        if RESERVE_2006_2009_START_DAY <= d_i <= RESERVE_2006_2009_END_DAY:
            reserve_dropped += 1
            seg_ids.append("EXCLUDED_RESERVE_2006_2009")
            roles.append("excluded")
            continue
        matched: CalendarSegmentSpec | None = None
        for spec in allowed_segments:
            if spec.contains(d_i):
                matched = spec
                break
        if matched is None:
            seg_ids.append("EXCLUDED_OUTSIDE_ALLOWLIST")
            roles.append("excluded")
        else:
            seg_ids.append(matched.segment_id)
            roles.append(matched.role)

    is_seg_start = np.zeros((t_len,), dtype=bool)
    prev_active_day: int | None = None
    prev_seg_id: str | None = None
    for t in range(t_len):
        sid = seg_ids[t]
        if roles[t] == "excluded":
            continue
        d_i = int(days[t])
        if (
            prev_seg_id is None
            or sid != prev_seg_id
            or (prev_active_day is not None and (d_i - prev_active_day) > int(cfg.gap_reset_days))
        ):
            is_seg_start[t] = True
        prev_active_day = d_i
        prev_seg_id = sid

    # Track contiguous segment runs & excluded barriers in O(T) so multi-horizon targets
    # (`1, 5, 10, 21, 63, 126, 252` sessions) never false-drop on total calendar span > 30d
    # while still blocking ANY internal `> gap_reset_days` discontinuity or excluded day!
    continuous_run = np.cumsum(is_seg_start, dtype=np.int64)
    cum_excluded = np.cumsum(
        np.fromiter((r == "excluded" for r in roles), dtype=np.int64, count=t_len)
    )

    # Enforce exact `segment(origin) == segment(entry) == segment(maturity)`, same contiguous run,
    # zero excluded days in `(t, t_mat]`, and `mat_day <= spec.epoch_day_max`
    valid_ex = np.zeros((t_len,), dtype=bool)
    purge_dropped = 0
    total_lag = int(entry_lag) + int(holding_sessions)
    for t in range(t_len):
        if roles[t] == "excluded":
            continue
        sid = seg_ids[t]
        spec = seg_by_id[sid]
        t_ent = t + int(entry_lag)
        t_mat = t + total_lag
        if t_mat >= t_len:
            purge_dropped += 1
            continue
        if (
            seg_ids[t_ent] == sid
            and seg_ids[t_mat] == sid
            and int(days[t_mat]) <= int(spec.epoch_day_max)
            and int(continuous_run[t]) == int(continuous_run[t_mat])
            and int(cum_excluded[t]) == int(cum_excluded[t_mat])
        ):
            valid_ex[t] = True
        else:
            purge_dropped += 1

    train_idx = np.array(
        [t for t in range(t_len) if roles[t] == "train" and valid_ex[t]], dtype=np.int64
    )
    cal_s2_idx = np.array(
        [t for t in range(t_len) if roles[t] == "cal_stage2" and valid_ex[t]], dtype=np.int64
    )
    cal_rl_idx = np.array(
        [t for t in range(t_len) if roles[t] == "cal_rl" and valid_ex[t]], dtype=np.int64
    )
    dev_idx = np.array(
        [t for t in range(t_len) if roles[t] == "dev" and valid_ex[t]], dtype=np.int64
    )

    n_tr = int(train_idx.size)
    train_w = np.ones((n_tr,), dtype=np.float64)
    early_mask = np.array(
        [seg_ids[int(t)] == cfg.modern_early.segment_id for t in train_idx.tolist()], dtype=bool
    )
    n_early = int(np.sum(early_mask))
    n_recent = n_tr - n_early
    if n_tr > 0 and n_early > 0 and n_recent > 0:
        if cfg.policy == "HISTORY_SHRUNK":
            pi_e = float(cfg.early_mass_fraction)
            w_e = (pi_e * float(n_tr)) / float(n_early)
            w_r = ((1.0 - pi_e) * float(n_tr)) / float(n_recent)
            train_w = np.where(early_mask, w_e, w_r)
        elif cfg.policy == "HISTORY_RECENT":
            train_w = np.where(early_mask, 0.0, float(n_tr) / float(n_recent))
        else:
            train_w = np.ones((n_tr,), dtype=np.float64)

    tot_w = float(np.sum(train_w)) if n_tr > 0 else 0.0
    early_mass = float(np.sum(train_w[early_mask]) / tot_w) if tot_w > 0.0 else 0.0
    recent_mass = float(np.sum(train_w[~early_mask]) / tot_w) if tot_w > 0.0 else 0.0

    return MultiEraCalendarPlan(
        enabled=True,
        policy=cfg.policy,
        session_days=days,
        segment_ids=tuple(seg_ids),
        roles=tuple(roles),
        is_segment_start=is_seg_start,
        example_valid_mask=valid_ex,
        train_indices=train_idx,
        train_sample_weights=train_w,
        cal_stage2_indices=cal_s2_idx,
        cal_rl_indices=cal_rl_idx,
        dev_indices=dev_idx,
        reserve_dropped_count=reserve_dropped,
        purge_boundary_dropped_count=purge_dropped,
        early_train_mass_realized=early_mass,
        recent_train_mass_realized=recent_mass,
    )


def assert_zero_survivorship_missingness_leak(
    feature_blocks: Mapping[str, np.ndarray],
    active_mask: np.ndarray,
    session_days: Sequence[int] | np.ndarray,
    *,
    eligibility_mask: np.ndarray | None = None,
    asset_ids: np.ndarray | None = None,
    base_ticker_cutoff_uid: int | None = None,
    base_asset_mask: np.ndarray | None = None,
    feature_names_by_block: Mapping[str, Sequence[str]] | None = None,
    config: INV85Config | None = None,
) -> dict[str, Any]:
    """Sealed Wave 3C `INV-85-R2` auditor enforcing Reserve/EVAL/int64 seals pre-materialization."""
    days = _validate_epoch_days_1d(session_days, name="session_days")
    if config is not None:
        if int(config.max_allowed_epoch_day) >= MODE_B_EPOCH_DAY:
            raise SurvivorshipMissingnessLeakError(
                f"MODE_B_SEAL_BREACH: max_allowed_epoch_day={config.max_allowed_epoch_day}"
            )
        if int(config.max_allowed_epoch_day) > DEV_END_DAY:
            raise SurvivorshipMissingnessLeakError(
                f"DISCOVERY_SEAL_BREACH: max_allowed_epoch_day={config.max_allowed_epoch_day} > "
                f"{DEV_END_DAY}"
            )
    if days.size > 0:
        cal_cap = (
            min(int(config.max_allowed_epoch_day), DEV_END_DAY)
            if config is not None
            else DEV_END_DAY
        )
        segment_multi_era_calendar(
            days,
            config=MultiEraCalendarConfig(enabled=False, max_allowed_epoch_day=cal_cap),
        )
    return _base_assert_zero_survivorship_missingness_leak(
        feature_blocks,
        active_mask,
        days,
        eligibility_mask=eligibility_mask,
        asset_ids=asset_ids,
        base_ticker_cutoff_uid=base_ticker_cutoff_uid,
        base_asset_mask=base_asset_mask,
        feature_names_by_block=feature_names_by_block,
        config=config,
    )


@dataclass(frozen=True)
class DS1StratifiedSSLPlan:
    """`T2-AUD-01` fix capping DS1-to-DS2 optimizer-step ratio via stratified subsampling."""

    enabled: bool
    epoch_idx: int
    selected_ds1_indices: np.ndarray  # [n_ds1_sel] sorted chronological indices into ds1_days
    n_ds1_total: int
    n_ds1_selected: int
    n_ds2: int
    w_ds1_per_session: float
    w_ds2_per_session: float
    target_ds1_mass: float
    realized_ds1_mass: float
    ds1_to_ds2_step_ratio: float
    decade_counts: dict[int, int]


def _epoch_day_to_calendar_year(day_int: int) -> int:
    """Fast exact civil year from UTC epoch day (Howard Hinnant algorithm, stdlib-free)."""
    z = int(day_int) + 719468
    era = z // 146097 if z >= 0 else (z - 146096) // 146097
    doe = z - era * 146097
    yoe = (doe - doe // 1460 + doe // 36524 - doe // 146096) // 365
    y = yoe + era * 400
    doy = doe - (365 * yoe + yoe // 4 - yoe // 100)
    mp = (5 * doy + 2) // 153
    m = mp + 3 if mp < 10 else mp - 9
    return int(y + (1 if m <= 2 else 0))


def plan_ds1_stratified_ssl_epoch(
    ds1_days: Sequence[int] | np.ndarray,
    n_ds2: int,
    *,
    epoch_idx: int = 0,
    target_ds1_mass: float = 0.03,
    max_ds1_to_ds2_step_ratio: float = 1.0,
    seed: int = 42,
    enabled: bool = True,
) -> DS1StratifiedSSLPlan:
    """Stratified per-epoch DS1 (`1926-1999`) subsampling fixing `T2-AUD-01` optimizer hijack.

    Under scale-invariant `SF-Muon` / `AdamW`, tiny linear loss weights `w_1` cancel inside
    `g / (sqrt(v) + eps)` and `PolarExpress(M)` whenever pure-DS1 micro-batches outnumber DS2
    steps (`19,611` vs `504` -> `97.5%` DS1 steps!). Capping `n_ds1_selected <= ratio * n_ds2`
    (default `1.0 * n_ds2`) with decade-stratified rotation across epochs guarantees BOTH exact
    linear era mass `target_ds1_mass` AND bounded scale-invariant optimizer-step share!
    """
    days = _validate_epoch_days_1d(ds1_days, name="ds1_days")
    n_tot = int(days.size)
    n2 = int(n_ds2)
    if n2 < 1:
        raise ValueError(f"n_ds2 must be >= 1; got {n2}")
    if n_tot > 1 and np.any(np.diff(days) <= 0):
        raise ValueError("ds1_days must be strictly increasing UTC epoch days (no duplicates)")
    if n_tot > 0 and int(np.max(days)) > DS1_MAX_EPOCH_DAY:
        raise SurvivorshipMissingnessLeakError(
            f"DS1_BOUNDARY_BREACH: ds1_days max={int(np.max(days))} > {DS1_MAX_EPOCH_DAY} "
            "(DS1 must stay strictly pre-2000!)"
        )
    if not math.isfinite(float(target_ds1_mass)) or not (0.0 <= float(target_ds1_mass) < 1.0):
        raise ValueError(f"target_ds1_mass must be finite in [0, 1); got {target_ds1_mass}")
    if (
        not math.isfinite(float(max_ds1_to_ds2_step_ratio))
        or float(max_ds1_to_ds2_step_ratio) <= 0.0
    ):
        raise ValueError(
            f"max_ds1_to_ds2_step_ratio must be finite > 0; got {max_ds1_to_ds2_step_ratio}"
        )

    if not enabled or n_tot == 0 or float(target_ds1_mass) == 0.0:
        sel = (
            np.arange(n_tot, dtype=np.int64)
            if (not enabled and n_tot > 0)
            else np.empty((0,), dtype=np.int64)
        )
        n_sel = int(sel.size)
        w1 = (
            (float(target_ds1_mass) / (1.0 - float(target_ds1_mass))) * (float(n2) / float(n_sel))
            if (n_sel > 0 and float(target_ds1_mass) > 0.0)
            else 0.0
        )
        mass = (n_sel * w1) / (n_sel * w1 + float(n2)) if (n_sel * w1 + float(n2)) > 0.0 else 0.0
        return DS1StratifiedSSLPlan(
            enabled=enabled,
            epoch_idx=int(epoch_idx),
            selected_ds1_indices=sel,
            n_ds1_total=n_tot,
            n_ds1_selected=n_sel,
            n_ds2=n2,
            w_ds1_per_session=float(w1),
            w_ds2_per_session=1.0,
            target_ds1_mass=float(target_ds1_mass),
            realized_ds1_mass=float(mass),
            ds1_to_ds2_step_ratio=float(n_sel) / float(n2),
            decade_counts={},
        )

    cap = int(math.floor(float(max_ds1_to_ds2_step_ratio) * float(n2)))
    if cap <= 0:
        return DS1StratifiedSSLPlan(
            enabled=True,
            epoch_idx=int(epoch_idx),
            selected_ds1_indices=np.empty((0,), dtype=np.int64),
            n_ds1_total=n_tot,
            n_ds1_selected=0,
            n_ds2=n2,
            w_ds1_per_session=0.0,
            w_ds2_per_session=1.0,
            target_ds1_mass=float(target_ds1_mass),
            realized_ds1_mass=0.0,
            ds1_to_ds2_step_ratio=0.0,
            decade_counts={},
        )
    target_n1 = min(n_tot, cap)

    # Group DS1 indices by decade (`1920, 1930, ..., 1990`) for era-balanced rotation
    decade_buckets: dict[int, list[int]] = {}
    for idx_i, d_val in enumerate(days.tolist()):
        dec = (_epoch_day_to_calendar_year(int(d_val)) // 10) * 10
        decade_buckets.setdefault(dec, []).append(idx_i)
    decades_sorted = sorted(decade_buckets.keys())

    rng = np.random.default_rng(int(seed) + 10007 * int(epoch_idx))
    chosen: list[int] = []
    decade_counts: dict[int, int] = {}

    if target_n1 >= n_tot:
        chosen = list(range(n_tot))
        decade_counts = {dec: len(decade_buckets[dec]) for dec in decades_sorted}
    else:
        # Proportional + minimum-1 floor allocation across decades, capped by bucket sizes
        alloc: dict[int, int] = {dec: 0 for dec in decades_sorted}
        rem = target_n1
        # Give each decade proportional quota first
        raw_quotas = {
            dec: (float(len(decade_buckets[dec])) / float(n_tot)) * float(target_n1)
            for dec in decades_sorted
        }
        for dec in decades_sorted:
            q_floor = min(len(decade_buckets[dec]), int(math.floor(raw_quotas[dec])))
            alloc[dec] = q_floor
            rem -= q_floor
        # Distribute remainder deterministically by largest fractional part (Hamilton method)
        frac_order = sorted(
            decades_sorted,
            key=lambda dec: (raw_quotas[dec] - float(alloc[dec]), -dec),
            reverse=True,
        )
        for dec in frac_order:
            if rem <= 0:
                break
            if alloc[dec] < len(decade_buckets[dec]):
                alloc[dec] += 1
                rem -= 1
        # Rotate offset per epoch inside deterministic decade permutation for full coverage
        for dec in decades_sorted:
            k_take = alloc[dec]
            if k_take <= 0:
                continue
            b_arr = np.asarray(decade_buckets[dec], dtype=np.int64)
            base_perm = np.random.default_rng(int(seed) + 97 * int(dec)).permutation(b_arr)
            offset = (int(epoch_idx) * k_take) % int(base_perm.size)
            rolled = np.roll(base_perm, -offset)
            # Small deterministic tie jitter only when bucket wraps completely
            pick = (
                rolled[:k_take]
                if k_take <= int(rolled.size)
                else rng.choice(b_arr, size=k_take, replace=False)
            )
            chosen.extend(int(v) for v in pick.tolist())
            decade_counts[dec] = int(pick.size)

    sel_sorted = np.sort(np.asarray(chosen, dtype=np.int64))
    n_sel = int(sel_sorted.size)
    pi1 = float(target_ds1_mass)
    w1 = (pi1 / (1.0 - pi1)) * (float(n2) / float(n_sel))
    realized = (float(n_sel) * w1) / (float(n_sel) * w1 + float(n2))

    return DS1StratifiedSSLPlan(
        enabled=True,
        epoch_idx=int(epoch_idx),
        selected_ds1_indices=sel_sorted,
        n_ds1_total=n_tot,
        n_ds1_selected=n_sel,
        n_ds2=n2,
        w_ds1_per_session=float(w1),
        w_ds2_per_session=1.0,
        target_ds1_mass=pi1,
        realized_ds1_mass=float(realized),
        ds1_to_ds2_step_ratio=float(n_sel) / float(n2),
        decade_counts=decade_counts,
    )


def interleave_ds1_ds2_indices(
    ds1_indices: Sequence[int] | np.ndarray,
    ds2_indices: Sequence[int] | np.ndarray,
    *,
    accum_steps: int = 8,
) -> list[tuple[str, int]]:
    """Interleave DS1 & DS2 per `accum_steps` window so `w_ds1` never cancels in AdamW/Muon."""
    a1 = [int(i) for i in np.asarray(ds1_indices, dtype=np.int64).reshape(-1).tolist()]
    a2 = [int(i) for i in np.asarray(ds2_indices, dtype=np.int64).reshape(-1).tolist()]
    n1, n2 = len(a1), len(a2)
    if n1 == 0:
        return [("ds2", i) for i in a2]
    if n2 == 0:
        return [("ds1", i) for i in a1]
    if int(accum_steps) < 1:
        raise ValueError(f"accum_steps must be >= 1; got {accum_steps}")

    # Bresenham-style proportional interleaving preserves exact order inside DS1 and inside DS2
    # while ensuring every `accum_steps` chunk contains DS2 sessions alongside DS1!
    out: list[tuple[str, int]] = []
    i1 = 0
    i2 = 0
    total = n1 + n2
    for _ in range(total):
        want_ds1 = (i1 < n1) and (i2 >= n2 or (i1 + 0.5) / float(n1) < (i2 + 0.5) / float(n2))
        if want_ds1:
            out.append(("ds1", a1[i1]))
            i1 += 1
        else:
            out.append(("ds2", a2[i2]))
            i2 += 1
    return out


# ---------------------------------------------------------------------------
# 3. Core FP64 Primitives: Tie-Safe Full-N Blom, Size-Resid Amihud, FFD, LOO, Levy
# ---------------------------------------------------------------------------


def _rank_input(
    x: np.ndarray,
    valid: np.ndarray | None = None,
    *,
    tol: float = 1e-12,
) -> np.ndarray:
    """Collapse non-chaining IEEE-754 near-ties within `tol * max(1, |u|, |v|)` before Blom.

    Prevents non-binary corporate-action rebases (e.g. `x3`) from splitting economically
    identical FP64 paths into distinct midranks while blocking chain collapse across genuinely
    distinct monotone sequences via the full-group span check.
    """
    a = np.asarray(x, dtype=np.float64).reshape(-1).copy()
    keep = np.isfinite(a)
    if valid is not None:
        vm = np.asarray(valid, dtype=bool).reshape(-1)
        if vm.size == a.size:
            keep &= vm
    good = np.flatnonzero(keep)
    if good.size < 2:
        a[a == 0.0] = 0.0
        return a

    ix = good[np.argsort(a[good], kind="mergesort")]
    v = a[ix]
    v_lo = v[:-1]
    v_hi = v[1:]
    scale = np.maximum(1.0, np.maximum(np.abs(v_lo), np.abs(v_hi)))
    near = (v_hi / scale - v_lo / scale) <= float(tol)

    pos = np.arange(v.size, dtype=np.int64)
    start = np.maximum.accumulate(np.where(np.r_[True, ~near], pos, 0))
    stop = np.minimum.accumulate(np.where(np.r_[~near, True], pos, v.size - 1)[::-1])[::-1]

    group_scale = np.maximum(1.0, np.maximum(np.abs(v[start]), np.abs(v[stop])))
    collapse = (v[stop] / group_scale - v[start] / group_scale) <= float(tol)
    a[ix] = np.where(collapse, v[start], v)
    a[a == 0.0] = 0.0
    return a


def blom_rank_gauss_full_n_tie_safe_1d(
    x: np.ndarray,
    valid_mask: np.ndarray | None = None,
    *,
    alpha: float = 0.375,
    min_valid: int = 3,
    clip_abs: float = 4.5,
) -> np.ndarray:
    """Tie-safe full-`N` Blom Rank-Gauss (`#693` SG-6 cure for `-3.0235` tail tie wall).

    Always ranks across ALL active assets `N_t` with non-chaining FP64 near-tie collapse
    (`_rank_input`, `tol=1e-12`), deterministic tie-averaged midranks (`mergesort`),
    `-0.0 -> +0.0` canonicalization, zero storage-order dependence (`0-ULP` B01), and `0.0` on
    degenerate/inactive slots.
    """
    return blom_rank_gauss_1d(
        _rank_input(x, valid_mask),
        valid_mask,
        alpha=float(alpha),
        min_valid=int(min_valid),
        clip_abs=float(clip_abs),
    )


def residualize_amihud_by_size_fp64(
    amihud_log_n: np.ndarray,
    lag_adv_21_n: np.ndarray,
    valid_mask_n: np.ndarray,
    *,
    ridge_lambda: float = 1e-4,
    min_valid: int = 5,
) -> np.ndarray:
    """Cross-sectionally orthogonalize `amihud_21d_log` against `[1, log(1 + lag_ADV_21)]`.

    Reduces linear ADV/size collinearity strictly within session `t` using lagged `t-1` `ADV_21`
    (`0-ULP` causal); cohort-level `INV-85-R2` parity remains subject to empirical verification
    on authorized data (since equal-ADV cohort separation is not eliminated by linear ADV
    residualization alone).
    """
    ami = np.asarray(amihud_log_n, dtype=np.float64).reshape(-1)
    adv = np.asarray(lag_adv_21_n, dtype=np.float64).reshape(-1)
    vm = np.asarray(valid_mask_n, dtype=bool).reshape(-1)
    n = int(ami.size)
    out = np.full((n,), np.nan, dtype=np.float64)

    ok = vm & np.isfinite(ami) & np.isfinite(adv) & (adv >= 0.0)
    cnt = int(np.sum(ok))
    if cnt < int(min_valid):
        return np.where(vm & np.isfinite(ami), ami, np.nan)

    y = ami[ok]
    x = np.log1p(np.maximum(adv[ok], 0.0))
    xm = float(np.mean(x))
    ym = float(np.mean(y))
    xc = x - xm
    yc = y - ym
    vx = float(np.dot(xc, xc)) / float(cnt)
    if vx <= 1e-12:
        out[ok] = yc
        return out
    cxy = float(np.dot(xc, yc)) / float(cnt)
    slope = cxy / (vx + float(ridge_lambda))
    out[ok] = yc - slope * xc
    return out


def compute_centered_ffd_weights_fp64(d: float = 0.35, width: int = 64) -> np.ndarray:
    """Exact fractional differentiation weights `w_0..w_{L-1}` (`Lopez de Prado 2018`).

    When applied to centered log-prices `log(C_{t-k}) - log(C_{t-L+1})`, exact price-level
    scaling `C -> c * C` shifts every term by `log(c) - log(c) == 0.0`, curing `#626 §12`
    rebase leakage (`sum w_k != 0`) identically!
    """
    if not (0.0 < float(d) < 1.0):
        raise ValueError(f"FFD order d must be in (0, 1); got {d}")
    w_len = int(width)
    if w_len < 2:
        raise ValueError(f"FFD width must be >= 2; got {w_len}")
    w = np.empty((w_len,), dtype=np.float64)
    w[0] = 1.0
    for k in range(1, w_len):
        w[k] = -w[k - 1] * (float(d) - float(k) + 1.0) / float(k)
    return w


def _exclusive_sum_axis0_fp64(x_arr: np.ndarray) -> np.ndarray:
    """Exact `O(N * ...)` exclusive sum along axis 0 (`sum_{j != i} x[j]`, 0 `tot-self` cancel)."""
    n_rows = int(x_arr.shape[0])
    if n_rows <= 1:
        return np.zeros_like(x_arr, dtype=np.float64)
    out = np.zeros_like(x_arr, dtype=np.float64)
    np.cumsum(x_arr[:-1], axis=0, dtype=np.float64, out=out[1:])
    suffix = np.zeros_like(x_arr, dtype=np.float64)
    np.cumsum(x_arr[:0:-1], axis=0, dtype=np.float64, out=suffix[1:])
    out += suffix[::-1]
    return out


def compute_loo_soft_cluster_spillover_fp64(
    returns_n: np.ndarray,
    soft_p_ng: np.ndarray,
    leader_w_n: np.ndarray,
    valid_mask_n: np.ndarray,
    *,
    eps: float = 0.0,
    return_peer_ok: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Exact `O(N * G)` leave-one-out soft/hard-cluster peer spillover with ZERO self-bleed.

    Uses two-sided prefix/suffix exclusive summation (`_exclusive_sum_axis0_fp64`, ZERO
    `tot - self` catastrophic cancellation down to `1e-14` neighbor weights), renormalizes
    available peer simplex mass across clusters with peers, and guarantees
    `d(out[i]) / d(returns_n[i]) == 0.0` (`0-bit`!) for every asset `i`. When
    `return_peer_ok=True`, returns `(spillover_n, peer_ok_n)` so singletons can be masked cleanly.
    """
    ret = np.asarray(returns_n, dtype=np.float64).reshape(-1)
    p_mat = np.asarray(soft_p_ng, dtype=np.float64)
    lw = np.asarray(leader_w_n, dtype=np.float64).reshape(-1)
    vm = np.asarray(valid_mask_n, dtype=bool).reshape(-1)

    ok_ret = vm & np.isfinite(ret) & np.isfinite(lw) & (lw >= 0.0)
    ret_c = np.where(ok_ret, ret, 0.0)
    lw_c = np.where(ok_ret, lw, 0.0)
    p_ok = np.where(np.isfinite(p_mat), np.maximum(p_mat, 0.0), 0.0)

    w_eff = lw_c[:, None] * p_ok  # [N, G]
    wx = w_eff * ret_c[:, None]  # [N, G]
    loo_num = _exclusive_sum_axis0_fp64(wx)  # [N, G] — exact 0-bit j != i!
    loo_den = _exclusive_sum_axis0_fp64(w_eff)  # [N, G] — exact 0-bit j != i!
    thr = max(float(eps), 0.0)
    has_peers = loo_den > thr
    loo_mean = np.where(has_peers, loo_num / np.where(has_peers, loo_den, 1.0), 0.0)
    p_avail = np.where(has_peers, p_ok, 0.0)
    p_avail_sum = np.sum(p_avail, axis=1)  # [N]
    peer_ok = vm & (p_avail_sum > 1e-12)
    out_raw = np.sum(p_avail * loo_mean, axis=1) / np.where(peer_ok, p_avail_sum, 1.0)
    out = np.where(peer_ok, out_raw, 0.0)
    if return_peer_ok:
        return out, peer_ok
    return out


def compute_zero_sync_cssa_landmarks_fp64(
    x_nd: np.ndarray,
    soft_p_ng: np.ndarray,
    valid_mask_n: np.ndarray,
    *,
    n_landmarks: int = 11,
    eps: float = 1e-6,
) -> np.ndarray:
    """Zero-sync `CS-SSA` sector landmarks `L_2..L_12` (`[n_landmarks, D]`) in `1` GEMM (`#690`).

    Replaces `.item()`-syncing Python loops in `ssa_cross_sectional.py:752,768` with a single
    vectorized `P^T @ X` matrix product (`O(N * L * D)`, CUDAGraph-safe) using per-feature
    finite denominators `P^T @ finite(X)` so partial NaNs never bias cluster means.
    """
    x = np.asarray(x_nd, dtype=np.float64)
    p_mat = np.asarray(soft_p_ng, dtype=np.float64)
    vm = np.asarray(valid_mask_n, dtype=bool).reshape(-1)
    _n, d = int(x.shape[0]), int(x.shape[1])
    k_use = min(int(n_landmarks), int(p_mat.shape[1]))

    finite_x = vm[:, None] & np.isfinite(x)
    x_ok = np.where(finite_x, x, 0.0)
    p_sub = np.where(
        vm[:, None] & np.isfinite(p_mat[:, :k_use]), np.maximum(p_mat[:, :k_use], 0.0), 0.0
    )
    den = p_sub.T @ finite_x.astype(np.float64)  # [k_use, D] per-feature finite weight sum!
    num = p_sub.T @ x_ok  # [k_use, D]
    valid_gd = den > float(eps)
    lm_k = np.where(valid_gd, num / np.where(valid_gd, den, 1.0), 0.0)
    if k_use == int(n_landmarks):
        return lm_k
    out = np.zeros((int(n_landmarks), d), dtype=np.float64)
    out[:k_use] = lm_k
    return out


class SlidingLevyAreaFP64:
    """Exact FP64 `O(N)` streaming depth-2 signed Levy area (`A18`, `T2-AUD-05` FIXED!).

    Computes for every asset `i` over sliding window of `L` increments `{(u_k, v_k)}`:
        `A_i = 0.5 * sum_{0 <= j < k < L} (u_j v_k - v_j u_k)`
    with exact append:
        `A <- A + 0.5 * (U * v - V * u); U <- U + u; V <- V + v`
    and exact `T2-AUD-05` fixed oldest-element removal:
        `A <- A - 0.5 * (u_0 * V - v_0 * U); U <- U - u_0; V <- V - v_0`
    strictly in IEEE-754 FP64, with periodic exact drift refresh AND hard zero reset on every
    `> 30d` calendar discontinuity!
    """

    def __init__(self, window: int, n_assets: int, *, refresh_every: int = 256) -> None:
        if int(window) < 2:
            raise ValueError(f"window must be >= 2; got {window}")
        self.window = int(window)
        self.n_assets = int(n_assets)
        self.refresh_every = int(refresh_every)
        self.buf_u = np.zeros((self.window, self.n_assets), dtype=np.float64)
        self.buf_v = np.zeros((self.window, self.n_assets), dtype=np.float64)
        self.buf_ok = np.zeros((self.window, self.n_assets), dtype=np.uint8)
        self.sum_u = np.zeros((self.n_assets,), dtype=np.float64)
        self.sum_v = np.zeros((self.n_assets,), dtype=np.float64)
        self.area = np.zeros((self.n_assets,), dtype=np.float64)
        self.cnt = np.zeros((self.n_assets,), dtype=np.int32)
        self.ptr = 0
        self.filled = 0
        self.steps = 0

    def reset(self) -> None:
        self.buf_u.fill(0.0)
        self.buf_v.fill(0.0)
        self.buf_ok.fill(0)
        self.sum_u.fill(0.0)
        self.sum_v.fill(0.0)
        self.area.fill(0.0)
        self.cnt.fill(0)
        self.ptr = 0
        self.filled = 0
        self.steps = 0

    def _exact_recompute(self) -> None:
        """Exact `O(L * N)` FP64 recompute from active chronological ring entries (0 drift)."""
        m = self.filled
        self.sum_u.fill(0.0)
        self.sum_v.fill(0.0)
        self.area.fill(0.0)
        if m == 0:
            self.cnt.fill(0)
            return
        start = self.ptr if m == self.window else 0
        for offset in range(m):
            slot = (start + offset) % self.window
            uk = self.buf_u[slot]
            vk = self.buf_v[slot]
            self.area += 0.5 * (self.sum_u * vk - self.sum_v * uk)
            self.sum_u += uk
            self.sum_v += vk
        self.cnt = np.sum(self.buf_ok, axis=0, dtype=np.int32)

    def push(
        self, u_n: np.ndarray, v_n: np.ndarray, ok_n: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        ok = np.asarray(ok_n, dtype=bool).reshape(self.n_assets)
        u_in = np.asarray(u_n, dtype=np.float64).reshape(self.n_assets)
        v_in = np.asarray(v_n, dtype=np.float64).reshape(self.n_assets)
        ok_clean = ok & np.isfinite(u_in) & np.isfinite(v_in)
        u_c = np.where(ok_clean, u_in, 0.0)
        v_c = np.where(ok_clean, v_in, 0.0)
        ok_u8 = ok_clean.astype(np.uint8)

        p = self.ptr
        # 1) Remove oldest increment (u_0, v_0) when ring is full (`T2-AUD-05` fixed!)
        if self.filled == self.window:
            u0 = self.buf_u[p]
            v0 = self.buf_v[p]
            self.area -= 0.5 * (u0 * self.sum_v - v0 * self.sum_u)
            self.sum_u -= u0
            self.sum_v -= v0
            self.cnt -= self.buf_ok[p].astype(np.int32)
        else:
            self.filled += 1

        # 2) Append newest increment (u, v)
        self.area += 0.5 * (self.sum_u * v_c - self.sum_v * u_c)
        self.sum_u += u_c
        self.sum_v += v_c
        self.buf_u[p] = u_c
        self.buf_v[p] = v_c
        self.buf_ok[p] = ok_u8
        self.cnt += ok_u8.astype(np.int32)

        self.ptr = (p + 1) % self.window
        self.steps += 1
        if self.refresh_every > 0 and (self.steps % self.refresh_every == 0):
            self._exact_recompute()
        # Exact zeroing whenever either increment channel is identically zero across the window
        # (eliminates IEEE-754 subtraction ghost area and phantom Blom ranks!).
        u_zero = np.max(np.abs(self.buf_u), axis=0) == 0.0
        v_zero = np.max(np.abs(self.buf_v), axis=0) == 0.0
        zero_win = u_zero | v_zero
        if np.any(zero_win):
            self.area = np.where(zero_win, 0.0, self.area)
            if np.any(u_zero):
                self.sum_u = np.where(u_zero, 0.0, self.sum_u)
            if np.any(v_zero):
                self.sum_v = np.where(v_zero, 0.0, self.sum_v)
        return self.area.copy(), self.cnt.copy()


# ---------------------------------------------------------------------------
# 4. Internal Fixed-Window Streaming Rings (Exact Prefix-Truncation Safe!)
# ---------------------------------------------------------------------------


class _FixedSumRing:
    """Fixed-width `O(1)`-per-step masked rolling sum/count ring (`0.0` prefix-truncation exact)."""

    def __init__(self, window: int, n_assets: int, *, refresh_every: int = 256) -> None:
        self.window = int(window)
        self.n_assets = int(n_assets)
        self.refresh_every = int(refresh_every)
        self.buf_val = np.zeros((self.window, self.n_assets), dtype=np.float64)
        self.buf_ok = np.zeros((self.window, self.n_assets), dtype=np.uint8)
        self.sum_val = np.zeros((self.n_assets,), dtype=np.float64)
        self.cnt = np.zeros((self.n_assets,), dtype=np.int32)
        self.ptr = 0
        self.steps = 0

    def reset(self) -> None:
        self.buf_val.fill(0.0)
        self.buf_ok.fill(0)
        self.sum_val.fill(0.0)
        self.cnt.fill(0)
        self.ptr = 0
        self.steps = 0

    def push(self, val: np.ndarray, ok: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        ok_c = ok & np.isfinite(val)
        v_c = np.where(ok_c, val, 0.0)
        ok_u8 = ok_c.astype(np.uint8)
        p = self.ptr
        self.sum_val += v_c - self.buf_val[p]
        self.cnt += ok_u8.astype(np.int32) - self.buf_ok[p].astype(np.int32)
        self.buf_val[p] = v_c
        self.buf_ok[p] = ok_u8
        self.ptr = (p + 1) % self.window
        self.steps += 1
        if self.refresh_every > 0 and (self.steps % self.refresh_every == 0):
            self.sum_val = np.sum(self.buf_val, axis=0)
            self.cnt = np.sum(self.buf_ok, axis=0, dtype=np.int32)
        return self.sum_val, self.cnt


class _FixedExtremumRing:
    """Fixed-width 2-level block extremum ring (`O(W/B + B)`, exact prefix-truncation safe)."""

    def __init__(
        self, window: int, n_assets: int, *, mode: str = "max", block_size: int = 16
    ) -> None:
        self.window = int(window)
        self.n_assets = int(n_assets)
        self.mode = mode
        self.block_size = max(1, min(int(block_size), self.window))
        self.n_blocks = (self.window + self.block_size - 1) // self.block_size
        self.sentinel = -np.inf if mode == "max" else np.inf
        self.buf = np.full((self.window, self.n_assets), self.sentinel, dtype=np.float64)
        self.block_ext = np.full((self.n_blocks, self.n_assets), self.sentinel, dtype=np.float64)
        self.ptr = 0

    def reset(self) -> None:
        self.buf.fill(self.sentinel)
        self.block_ext.fill(self.sentinel)
        self.ptr = 0

    def push_and_query(self, val: np.ndarray, ok: np.ndarray) -> np.ndarray:
        ok_c = ok & np.isfinite(val)
        p = self.ptr
        self.buf[p] = np.where(ok_c, val, self.sentinel)
        b_idx = p // self.block_size
        b_s = b_idx * self.block_size
        b_e = min(b_s + self.block_size, self.window)
        if self.mode == "max":
            self.block_ext[b_idx] = np.max(self.buf[b_s:b_e], axis=0)
            out = np.max(self.block_ext, axis=0)
        else:
            self.block_ext[b_idx] = np.min(self.buf[b_s:b_e], axis=0)
            out = np.min(self.block_ext, axis=0)
        self.ptr = (p + 1) % self.window
        return out


# ---------------------------------------------------------------------------
# 5. `SCR-V15` + `Sym-ChA-v2` + `charts[N, 8]` + `O(N*K)` Relational Configs
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SCRV15Config:
    """Configuration for `SCR-V15` 100%-`INV-85-R2`-symmetric latent sectors & peer graph."""

    enabled: bool = True
    w_macro: int = 126
    half_life_macro: float = 42.0
    ridge_macro: float = 4.0
    min_obs_macro: int = 15
    eb_shrink_n0: float = 20.0
    w_rmt: int = 63
    k_rmt: int = 8
    min_obs_rmt: int = 21
    g_clusters: int = 16
    cluster_temp: float = 0.25
    cluster_mode: str = "soft"  # "soft" | "hard"
    k_rect_leadlag: int = 8
    protected_top_k_ref: int = 500
    sector_key_dim: int = 16
    prototype_online_lr: float = 0.05
    prototype_fit_end_day: int | None = MODERN_RECENT_END_DAY
    seed: int = 42

    def __post_init__(self) -> None:
        if int(self.w_macro) < 20:
            raise ValueError(f"w_macro must be >= 20; got {self.w_macro}")
        if not math.isfinite(float(self.half_life_macro)) or float(self.half_life_macro) <= 0.0:
            raise ValueError(f"half_life_macro must be finite > 0; got {self.half_life_macro}")
        if not math.isfinite(float(self.ridge_macro)) or float(self.ridge_macro) <= 0.0:
            raise ValueError(f"ridge_macro must be finite > 0; got {self.ridge_macro}")
        if int(self.min_obs_macro) < 2:
            raise ValueError(f"min_obs_macro must be >= 2; got {self.min_obs_macro}")
        if not math.isfinite(float(self.eb_shrink_n0)) or float(self.eb_shrink_n0) < 0.0:
            raise ValueError(f"eb_shrink_n0 must be finite >= 0; got {self.eb_shrink_n0}")
        if int(self.w_rmt) < 16:
            raise ValueError(f"w_rmt must be >= 16; got {self.w_rmt}")
        if int(self.k_rmt) < 1 or int(self.k_rmt) > int(self.w_rmt):
            raise ValueError(f"k_rmt must be in [1, w_rmt]; got {self.k_rmt}")
        if int(self.g_clusters) < 2:
            raise ValueError(f"g_clusters must be >= 2; got {self.g_clusters}")
        if not math.isfinite(float(self.cluster_temp)) or float(self.cluster_temp) <= 0.0:
            raise ValueError(f"cluster_temp must be finite > 0; got {self.cluster_temp}")
        if self.cluster_mode not in ("soft", "hard"):
            raise ValueError(f"cluster_mode must be 'soft' or 'hard'; got {self.cluster_mode!r}")
        if int(self.k_rect_leadlag) < 1:
            raise ValueError(f"k_rect_leadlag must be >= 1; got {self.k_rect_leadlag}")
        if int(self.protected_top_k_ref) < 8:
            raise ValueError(f"protected_top_k_ref must be >= 8; got {self.protected_top_k_ref}")
        if int(self.sector_key_dim) < 2 or (int(self.sector_key_dim) % 2 != 0):
            raise ValueError(
                f"sector_key_dim must be even >= 2 for SO(2) pairs; got {self.sector_key_dim}"
            )
        if not math.isfinite(float(self.prototype_online_lr)) or not (
            0.0 <= float(self.prototype_online_lr) <= 1.0
        ):
            raise ValueError(
                f"prototype_online_lr must be finite in [0, 1]; got {self.prototype_online_lr}"
            )
        if self.prototype_fit_end_day is not None:
            if int(self.prototype_fit_end_day) >= MODE_B_EPOCH_DAY:
                raise SurvivorshipMissingnessLeakError(
                    f"MODE_B_SEAL_BREACH: prototype_fit_end_day={self.prototype_fit_end_day}"
                )
            if int(self.prototype_fit_end_day) > DEV_END_DAY:
                raise SurvivorshipMissingnessLeakError(
                    f"DISCOVERY_SEAL_BREACH: prototype_fit_end_day={self.prototype_fit_end_day} > "
                    f"{DEV_END_DAY}"
                )


@dataclass(frozen=True)
class Wave3CSignalBundleConfig:
    """Unified Wave 3C config (`enabled=False` -> exact `0-ULP` pass-through!)."""

    enabled: bool = True
    scr: SCRV15Config = field(default_factory=SCRV15Config)
    calendar: MultiEraCalendarConfig = field(default_factory=MultiEraCalendarConfig)
    enable_sym_cha_v2: bool = True
    enable_charts_geom_8: bool = True
    enable_size_resid_amihud: bool = True
    enable_relational_a16_a17: bool = True
    enable_a18_levy_area: bool = True
    enable_chb_contagion_2: bool = True
    blom_mode_cha_v2: str = "full_n"  # "full_n" (fixes -3.0235 tail wall) | "protected_ref"
    blom_alpha: float = 0.375
    ffd_d: float = 0.35
    ffd_width: int = 64
    levy_window: int = 21
    gap_reset_days: int = 30
    max_allowed_epoch_day: int = DEV_END_EPOCH_DAY
    enforce_discovery_seal: bool = True
    enforce_calendar_allowlist: bool = False

    def __post_init__(self) -> None:
        if self.blom_mode_cha_v2 not in ("full_n", "protected_ref"):
            raise ValueError(f"Unsupported blom_mode_cha_v2: {self.blom_mode_cha_v2!r}")
        if not math.isfinite(float(self.blom_alpha)) or not (0.0 <= float(self.blom_alpha) <= 0.5):
            raise ValueError(f"blom_alpha must be finite in [0, 0.5]; got {self.blom_alpha}")
        if not math.isfinite(float(self.ffd_d)) or not (0.0 < float(self.ffd_d) < 1.0):
            raise ValueError(f"ffd_d must be finite in (0, 1); got {self.ffd_d}")
        if int(self.ffd_width) < 2:
            raise ValueError(f"ffd_width must be >= 2; got {self.ffd_width}")
        if int(self.levy_window) < 2:
            raise ValueError(f"levy_window must be >= 2; got {self.levy_window}")
        if int(self.gap_reset_days) < 1:
            raise ValueError(f"gap_reset_days must be >= 1; got {self.gap_reset_days}")
        if int(self.max_allowed_epoch_day) >= MODE_B_EPOCH_DAY:
            raise SurvivorshipMissingnessLeakError(
                f"MODE_B_SEAL_BREACH: max_allowed_epoch_day={self.max_allowed_epoch_day}"
            )
        if int(self.max_allowed_epoch_day) > DEV_END_DAY:
            raise SurvivorshipMissingnessLeakError(
                f"DISCOVERY_SEAL_BREACH: max_allowed_epoch_day={self.max_allowed_epoch_day} > "
                f"{DEV_END_DAY}"
            )


@dataclass(frozen=True)
class Wave3CSignalBundleResult:
    """Strict FP32 outputs (`0-ULP` OFF empty shapes when disabled) + `0`-XOR Ch-A/Ch-B split."""

    enabled: bool
    n_sessions: int
    n_assets: int
    b_macro: np.ndarray  # [T, N, 8] FP32
    u_rmt: np.ndarray  # [T, N, K_rmt] FP32
    soft_clusters: np.ndarray  # [T, N, G] FP32 (soft simplex or hard one-hot)
    company_type: np.ndarray  # [T, N, 10] FP32
    exposures_6: np.ndarray  # [T, N, 6] FP32 (drop-in for existing exposure_dim=6!)
    exposures_12: np.ndarray  # [T, N, 12] FP32 ([B_macro_8, c_0, c_1, c_3, c_4])
    rmt_loadings_5: np.ndarray  # [T, N, 5] FP32 (drop-in for existing rmt_dim=5!)
    sector_key: np.ndarray  # [T, N, D_sec] FP32 (unit-norm SO(2) pairs!)
    sym_cha_v2_extra: np.ndarray  # [T, N, 14] FP32
    charts_geom_8: np.ndarray  # [T, N, 8] FP32 (wakes Base51 charts[N, 8]!)
    charts_mod_mask: np.ndarray  # [T, N] FP32 (wakes mod_mask[:, 4] = 1.0!)
    amihud_21d_size_resid: np.ndarray  # [T, N] FP32
    rel_cha: np.ndarray  # [T, N, 6 or 7] FP32 (A16, A17, peer_mom, disp_rev, rect_LL, [A18])
    rel_chb: np.ndarray  # [T, N, 2] FP32 (`0`-XOR isolated Ch-B contagion!)
    is_segment_start: np.ndarray  # [T] bool
    prototypes_final: np.ndarray  # [G, 8 + K_rmt] FP64
    company_type_names: tuple[str, ...]
    sym_cha_v2_extra_names: tuple[str, ...]
    charts_geom_8_names: tuple[str, ...]
    rel_cha_names: tuple[str, ...]
    rel_chb_names: tuple[str, ...]


# ---------------------------------------------------------------------------
# 6. Helper Linear Algebra (Strict FP64, Zero `[N, N]` Allocation, B01 Safe)
# ---------------------------------------------------------------------------


def _deterministic_unit_prototypes(g_clusters: int, dim: int, seed: int) -> np.ndarray:
    """Deterministic unit-norm initial prototypes on `S^{dim-1}` (0 asset-order dependence)."""
    rng = np.random.default_rng(int(seed) + 31337)
    raw = rng.standard_normal((int(g_clusters), int(dim))).astype(np.float64)
    # Orthogonalize first min(G, dim) rows for well-spread initial coverage
    m_orth = min(int(g_clusters), int(dim))
    q_mat, _ = np.linalg.qr(raw[:m_orth].T)
    raw[:m_orth] = q_mat.T
    norms = np.maximum(np.linalg.norm(raw, axis=1, keepdims=True), 1e-12)
    return raw / norms


def _deterministic_so2_jl_matrix(in_dim: int, out_dim: int, seed: int) -> np.ndarray:
    """Deterministic orthogonal Johnson-Lindenstrauss projection matrix `[in_dim, out_dim]`."""
    rng = np.random.default_rng(int(seed) + 7919)
    mat = rng.standard_normal((int(in_dim), int(out_dim))).astype(np.float64)
    if int(in_dim) >= int(out_dim):
        q_mat, _ = np.linalg.qr(mat)
        return q_mat[:, : int(out_dim)]
    q_mat, _ = np.linalg.qr(mat.T)
    return q_mat.T


def _normalize_so2_pairs_fp64(vec_nd: np.ndarray, valid_n: np.ndarray) -> np.ndarray:
    """Normalize each adjacent `(cos, sin)` pair to unit norm on valid rows (`[1, 0]` fallback)."""
    n, d = int(vec_nd.shape[0]), int(vec_nd.shape[1])
    pairs = vec_nd.reshape(n, d // 2, 2)
    norms = np.hypot(pairs[:, :, 0], pairs[:, :, 1])
    good = valid_n[:, None] & np.isfinite(norms) & (norms > 1e-8)
    out = np.zeros_like(pairs, dtype=np.float64)
    out[:, :, 0] = np.where(good, pairs[:, :, 0] / np.where(good, norms, 1.0), 1.0)
    out[:, :, 1] = np.where(good, pairs[:, :, 1] / np.where(good, norms, 1.0), 0.0)
    out = np.where(valid_n[:, None, None], out, 0.0)
    return out.reshape(n, d)


def _orient_temporal_eigenvectors_fp64(v_wk: np.ndarray) -> np.ndarray:
    """Orient temporal eigenvectors `V_W[:, k]` deterministically by time index (B01-invariant!)."""
    out = v_wk.copy()
    for k in range(int(out.shape[1])):
        col = out[:, k]
        max_idx = int(np.argmax(np.abs(col)))
        if col[max_idx] < 0.0:
            out[:, k] = -col
    return out


def _compute_dual_gram_rmt_fp64(
    e_wn: np.ndarray,
    v_wn: np.ndarray,
    *,
    k_rmt: int,
    min_obs_rmt: int,
    prev_u_nk: np.ndarray | None,
    prev_active_n: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact `O(N * W^2)` Dual-Gram `W x W` Marchenko-Pastur SVD + `K x K` Procrustes (`#690`).

    ZERO `[N, N]` matrix allocated! Works identically from `N = 16` to `N = 15,000` with
    partial-history masking (`n_obs >= min_obs_rmt`, NO `complete_rows = np.all(...)` collapse!).
    """
    w_len, n_assets = int(e_wn.shape[0]), int(e_wn.shape[1])
    u_out = np.zeros((n_assets, int(k_rmt)), dtype=np.float64)
    eligible_n = np.zeros((n_assets,), dtype=bool)
    if w_len < int(min_obs_rmt) or n_assets < 2:
        return u_out, eligible_n

    v_clean = np.asarray(v_wn, dtype=bool) & np.isfinite(e_wn)
    v_f = v_clean.astype(np.float64)
    cnt_n = np.sum(v_f, axis=0)  # [N]
    eligible_n = cnt_n >= float(min_obs_rmt)
    n_act = int(np.sum(eligible_n))
    if n_act < 2:
        return u_out, np.zeros((n_assets,), dtype=bool)

    e_act = np.where(v_clean[:, eligible_n], e_wn[:, eligible_n], 0.0)  # [W, N_act]
    v_act = v_f[:, eligible_n]
    c_act = np.maximum(cnt_n[eligible_n], 1.0)
    mu_act = np.sum(e_act, axis=0, keepdims=True) / c_act[None, :]
    ec = (e_act - mu_act) * v_act
    sq_norm = np.sum(ec * ec, axis=0)  # [N_act]
    has_var = sq_norm > 1e-12
    z_act = np.where(has_var[None, :], ec / np.sqrt(np.where(has_var, sq_norm, 1.0))[None, :], 0.0)
    n_var = int(np.sum(has_var))
    if n_var < 2:
        return u_out, np.zeros((n_assets,), dtype=bool)

    # Dual W x W Gram (`63 x 63` -> < 0.05 ms, ZERO N x N!)
    gram_w = z_act @ z_act.T  # [W, W]
    gram_w = 0.5 * (gram_w + gram_w.T)
    eigvals, eigvecs = np.linalg.eigh(gram_w)
    order = np.argsort(eigvals)[::-1]
    eigvals = np.maximum(eigvals[order], 0.0)
    eigvecs = _orient_temporal_eigenvectors_fp64(eigvecs[:, order])

    k_eff = min(int(k_rmt), int(eigvals.size))
    top_vals = eigvals[:k_eff]
    top_vecs = eigvecs[:, :k_eff]  # [W, k_eff]

    # Exact Marchenko-Pastur upper bulk edge for unit-norm columns of length W-1:
    # `Z^T Z` has trace `n_var`; MP edge is `(1 + sqrt(n_var / (W - 1)))^2` scaled by
    # `(W - 1) / max(W - 1, 1)` = `(1 + sqrt(q))^2` when `Z` has std 1/sqrt(W-1).
    # Note: when `q = n_var / (W - 1)`, `lambda_plus = (1 + sqrt(q))^2 * (1 / (W - 1)) * (W - 1)`
    # Wait: verify trace! `E[tr(Z^T Z)] = n_var`. Average eigenvalue of `Z Z^T` (W-1 nonzero)
    # is `n_var / (W - 1) = q`. For Wishart `(1/W) X^T X` with trace `n_var`, average nonzero
    # eigenvalue is `n_var / W` and MP upper edge is `(1 + sqrt(n_var / W))^2` ONLY when scaled
    # by `1/W` (where each column has expected norm `1`). Let's check:
    # `||x_i||^2 ~ W`, so `z_i = x_i / sqrt(W)` has `||z_i||^2 ~ 1`, `tr(Z^T Z) ~ n_var`, and
    # `Z^T Z = (1/W) X^T X` -> MP upper edge is literally `(1 + sqrt(n_var / (W - 1)))^2 / (W - 1)`?
    # NO! Check `n_var = W`: `E[diag((1/W) X^T X)] = 1`, `tr = W`, `lambda_+ = (1 + 1)^2 = 4`!
    # Check `n_var = 10000, W = 63`: `tr = 10000`, `avg nonzero eig of G_W = 10000 / 62 = 161.3`,
    # and `(1 + sqrt(10000 / 62))^2 = (1 + 12.7)^2 = 187.7`! YES!! Exact!
    q_ratio = float(n_var) / float(max(w_len - 1, 1))
    lam_plus = (1.0 + math.sqrt(q_ratio)) ** 2
    # Ledoit-Wolf / Bun-Bouchaud-Potters shrinkage: preserve bulk-exceeding signal cleanly,
    # with smooth tiny soft-floor when synthetic/calm panels have weak factor modes.
    eta = np.where(
        top_vals > lam_plus, np.maximum(0.0, 1.0 - lam_plus / np.maximum(top_vals, 1e-12)), 0.0
    )
    if float(np.max(eta)) <= 1e-12:
        # Calm/low-N fallback: gentle spectral shrinkage relative to median bulk eigenvalue
        med_bulk = float(np.median(eigvals[: max(1, min(w_len - 1, n_var))]))
        eta = np.where(
            top_vals > med_bulk,
            0.25 * np.maximum(0.0, 1.0 - med_bulk / np.maximum(top_vals, 1e-12)),
            0.0,
        )

    scale = np.sqrt(eta / np.maximum(top_vals, 1e-8))  # [k_eff]
    u_tilde_act = (z_act.T @ top_vecs) * scale[None, :]  # [N_act, k_eff]
    u_tilde = np.zeros((n_assets, int(k_rmt)), dtype=np.float64)
    u_tilde[eligible_n, :k_eff] = u_tilde_act * math.sqrt(float(n_var))

    # Causal 8x8 Orthogonal Procrustes alignment against `U_{t-2}` on asset intersection
    if prev_u_nk is not None and prev_active_n is not None:
        inter = eligible_n & prev_active_n
        if int(np.sum(inter)) >= max(4, int(k_rmt)):
            cross_kk = prev_u_nk[inter].T @ u_tilde[inter]  # [K, K]
            if np.all(np.isfinite(cross_kk)) and float(np.linalg.norm(cross_kk)) > 1e-10:
                l_svd, _, rt_svd = np.linalg.svd(cross_kk, full_matrices=True)
                q_star = rt_svd.T @ l_svd.T  # minimizer of ||U_tilde Q - U_prev||_F^2
                u_tilde = u_tilde @ q_star

    u_out = np.where(eligible_n[:, None] & np.isfinite(u_tilde), u_tilde, 0.0)
    u_out[u_out == 0.0] = 0.0
    return u_out, eligible_n


def _compute_rect_leadlag_operator_fp64(
    e_wn: np.ndarray,
    v_wn: np.ndarray,
    *,
    k_ll: int,
    min_obs: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Low-rank `O(N * W^2)` lag-1 cross-covariance SVD (`M_LL = Z_curr^T Z_prev / (W-1)`).

    ZERO `[N, N]` matrix allocated! Returns `(U_rec [N, K], sigma_tilde [K], V_tx [N, K])` so
    session-`t` forecast runs in `O(N * K)` with exact self-exclusion (`sum_{j != i}`).
    """
    w_len, n_assets = int(e_wn.shape[0]), int(e_wn.shape[1])
    k_c = int(k_ll)
    u_rec = np.zeros((n_assets, k_c), dtype=np.float64)
    s_ll = np.zeros((k_c,), dtype=np.float64)
    v_tx = np.zeros((n_assets, k_c), dtype=np.float64)
    if w_len < max(int(min_obs), 4) or n_assets < 3:
        return u_rec, s_ll, v_tx

    v_clean = np.asarray(v_wn, dtype=bool) & np.isfinite(e_wn)
    v_f = v_clean.astype(np.float64)
    cnt = np.sum(v_f, axis=0)
    elig = cnt >= float(min_obs)
    n_act = int(np.sum(elig))
    if n_act < 3:
        return u_rec, s_ll, v_tx

    e_act = np.where(v_clean[:, elig], e_wn[:, elig], 0.0)
    v_act = v_f[:, elig]
    c_act = np.maximum(cnt[elig], 1.0)
    mu = np.sum(e_act, axis=0, keepdims=True) / c_act[None, :]
    ec = (e_act - mu) * v_act
    std = np.sqrt(np.maximum(np.sum(ec * ec, axis=0) / np.maximum(c_act - 1.0, 1.0), 0.0))
    has_v = std > 1e-8
    z = np.where(has_v[None, :], ec / np.where(has_v, std, 1.0)[None, :], 0.0)  # [W, N_act]
    z_curr = z[1:, :]  # [W-1, N_act]
    z_prev = z[:-1, :]  # [W-1, N_act]
    m_w = int(z_curr.shape[0])
    if m_w < 2:
        return u_rec, s_ll, v_tx

    # Exact dual QR factorization of Z_curr^T and Z_prev^T via `[W-1, W-1]` Gram Cholesky/SVD!
    # Let Z_curr^T = Q_c R_c (Q_c is N_act x r, R_c is r x (W-1)) -> here via SVD of `[W-1, W-1]`:
    # Gram_c = Z_curr @ Z_curr^T = V_c S_c^2 V_c^T  => Q_c = Z_curr^T V_c S_c^{-1} (orthonormal!)
    # Gram_p = Z_prev @ Z_prev^T = V_p S_p^2 V_p^T  => Q_p = Z_prev^T V_p S_p^{-1} (orthonormal!)
    # Then M_LL = (1/m_w) Z_curr^T Z_prev = Q_c [ (1/m_w) S_c V_c^T V_p S_p ] Q_p^T!
    # The core matrix `C_core = (1/m_w) S_c V_c^T V_p S_p` is strictly `[r_c, r_p]` <= `62 x 62`!
    gc_raw = z_curr @ z_curr.T
    gc = 0.5 * (gc_raw + gc_raw.T)
    gp_raw = z_prev @ z_prev.T
    gp = 0.5 * (gp_raw + gp_raw.T)
    ec_val, ec_vec = np.linalg.eigh(gc)
    ep_val, ep_vec = np.linalg.eigh(gp)
    keep_c = ec_val > 1e-8
    keep_p = ep_val > 1e-8
    if not (np.any(keep_c) and np.any(keep_p)):
        return u_rec, s_ll, v_tx

    sc = np.sqrt(ec_val[keep_c])
    vc = ec_vec[:, keep_c]
    sp = np.sqrt(ep_val[keep_p])
    vp = ep_vec[:, keep_p]

    core = ((sc[:, None] * (vc.T @ vp)) * sp[None, :]) / float(m_w)  # [r_c, r_p] <= 62 x 62
    uc_svd, sv_core, vpt_svd = np.linalg.svd(core, full_matrices=False)
    k_eff = min(k_c, int(sv_core.size))
    sv_top = sv_core[:k_eff]

    # Shrink singular values gently against finite-sample random-matrix noise floor
    # `s_noise = (1 + sqrt(n_var / m_w)) / sqrt(m_w)` (scaled by `1/sqrt(n_var)` for normalized dot)
    n_var = max(int(np.sum(has_v)), 2)
    q_ll = float(n_var) / float(max(m_w, 1))
    s_edge = (1.0 + math.sqrt(q_ll)) * math.sqrt(q_ll) / max(math.sqrt(float(m_w)), 1.0)
    # Use soft Benaych-Georges shrinkage so moderate lead-lag signal survives cleanly
    shrink = np.where(
        sv_top > 1e-8,
        sv_top / (sv_top + max(s_edge, 1e-3)),
        0.0,
    )
    # Project back to [N_act, k_eff] in O(N * W * K):
    # Q_c @ uc_svd = Z_curr^T @ (V_c @ diag(1/sc) @ uc_svd)
    wc_proj = (vc / sc[None, :]) @ uc_svd[:, :k_eff]  # [W-1, k_eff]
    wp_proj = (vp / sp[None, :]) @ vpt_svd[:k_eff, :].T  # [W-1, k_eff]
    u_rec[elig, :k_eff] = z_curr.T @ wc_proj
    v_tx[elig, :k_eff] = z_prev.T @ wp_proj
    s_ll[:k_eff] = (sv_top * shrink) / float(n_var)
    return u_rec, s_ll, v_tx


def _validate_bool_mask_2d(
    mask: Any, expected_shape: tuple[int, int] | None = None, *, name: str = "active_mask"
) -> np.ndarray:
    """Validate 2D boolean/binary mask without falling into `NaN -> True` bool casting."""
    if isinstance(mask, np.ma.MaskedArray):
        raise TypeError(f"{name} must be an unmasked array, not np.ma.MaskedArray")
    arr = np.asarray(mask)
    if arr.ndim != 2:
        raise ValueError(f"{name} must be 2D; got shape {tuple(arr.shape)}")
    if expected_shape is not None and tuple(arr.shape) != expected_shape:
        raise ValueError(f"{name} shape {tuple(arr.shape)} != expected {expected_shape}")
    if arr.dtype == np.bool_:
        return arr
    if np.issubdtype(arr.dtype, np.integer):
        if np.any((arr != 0) & (arr != 1)):
            raise ValueError(f"{name} integer mask must contain only {{0, 1}}")
        return arr.astype(bool)
    if np.issubdtype(arr.dtype, np.floating):
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"{name} contains non-finite values (NaN/Inf)")
        if np.any((arr != 0.0) & (arr != 1.0)):
            raise ValueError(f"{name} float mask must contain only {{0.0, 1.0}}")
        return arr.astype(bool)
    raise TypeError(f"{name} must be boolean or binary numeric {{0, 1}}; got dtype={arr.dtype}")


def _canonical_asset_order(
    asset_ids: Sequence[int] | np.ndarray | None, n_assets: int
) -> tuple[np.ndarray, np.ndarray] | None:
    """Validate unique `asset_ids` and return `(order, inv_order)` for `0-byte` `B01` invariance."""
    if asset_ids is None:
        return None
    if isinstance(asset_ids, np.ma.MaskedArray):
        raise TypeError("asset_ids must be an unmasked 1D integer sequence, not np.ma.MaskedArray")
    if isinstance(asset_ids, (str, bytes)):
        raise TypeError("asset_ids must be a 1D sequence of unique identifiers, not str/bytes")
    if isinstance(asset_ids, np.ndarray):
        aids = asset_ids
    else:
        seq_aids = list(asset_ids)
        if any(isinstance(v, (bool, np.bool_)) for v in seq_aids):
            raise ValueError("asset_ids must be integer dtype, not bool")
        if n_assets == 0 and len(seq_aids) == 0:
            empty_i64 = np.empty((0,), dtype=np.int64)
            return empty_i64, empty_i64
        aids = np.asarray(seq_aids)
    if aids.ndim != 1 or int(aids.size) != int(n_assets):
        raise ValueError(
            f"asset_ids must be 1D of length {n_assets}; got shape {tuple(aids.shape)}"
        )
    if aids.dtype.kind not in ("i", "u"):
        raise ValueError(f"asset_ids must be integer dtype; got dtype={aids.dtype}")
    order = np.argsort(aids, kind="mergesort")
    if n_assets > 1:
        sorted_aids = aids[order]
        if np.any(sorted_aids[1:] == sorted_aids[:-1]):
            raise ValueError("DUPLICATE_ASSET_IDS: asset_ids must be strictly unique")
    inv_order = np.argsort(order, kind="mergesort")
    return order, inv_order


def fit_spherical_prototypes_train_only(
    concept_coords_tnd: np.ndarray,
    active_mask_tn: np.ndarray,
    session_days: Sequence[int] | np.ndarray,
    *,
    g_clusters: int = 16,
    train_end_day: int = MODERN_RECENT_END_DAY,
    n_iters: int = 15,
    seed: int = 42,
    asset_ids: Sequence[int] | np.ndarray | None = None,
    max_allowed_epoch_day: int = DEV_END_EPOCH_DAY,
    enforce_discovery_seal: bool = True,
) -> np.ndarray:
    """Fit frozen spherical `k`-means cluster prototypes strictly on modern `train` allowlist.

    Enforces Mode-B (`< 19723`), Discovery (`<= min(max_allowed_epoch_day, 18627)`), Reserve
    (`13149..14609`), and authorized `train_end_day <= 17149` seals BEFORE materializing input
    tensors, restricts rows strictly to the positive modern train allowlist
    `[10957, 13148] U [14610, min(train_end_day, 17149)]` (blocking `10956` and `17150..17156`!),
    streams per session in FP64 without copying FP32 panels to FP64, and aligns canonically by
    `asset_ids` when supplied (`0-byte` `B01`).
    """
    if int(g_clusters) < 2:
        raise ValueError(f"g_clusters must be >= 2; got {g_clusters}")
    if int(n_iters) < 1:
        raise ValueError(f"n_iters must be >= 1; got {n_iters}")
    if int(max_allowed_epoch_day) >= MODE_B_EPOCH_DAY:
        raise SurvivorshipMissingnessLeakError(
            f"MODE_B_SEAL_BREACH: max_allowed_epoch_day={max_allowed_epoch_day}"
        )
    if int(max_allowed_epoch_day) > DEV_END_DAY:
        raise SurvivorshipMissingnessLeakError(
            f"DISCOVERY_SEAL_BREACH: max_allowed_epoch_day={max_allowed_epoch_day} > {DEV_END_DAY}"
        )

    days = _validate_epoch_days_1d(session_days, name="session_days")
    if days.size > 1 and np.any(np.diff(days) <= 0):
        raise ValueError("session_days must be strictly increasing UTC epoch days")
    if days.size > 0:
        max_d = int(np.max(days))
        if max_d >= MODE_B_EPOCH_DAY:
            raise SurvivorshipMissingnessLeakError(
                f"MODE_B_SEAL_BREACH: max_day={max_d} >= {MODE_B_EPOCH_DAY}"
            )
        disc_cap = min(int(max_allowed_epoch_day), DEV_END_DAY)
        if max_d > disc_cap:
            raise SurvivorshipMissingnessLeakError(
                f"DISCOVERY_SEAL_BREACH: max_day={max_d} > {disc_cap}"
            )
        has_reserve = np.any(
            (days >= RESERVE_2006_2009_START_DAY) & (days <= RESERVE_2006_2009_END_DAY)
        )
        if bool(has_reserve):
            raise SurvivorshipMissingnessLeakError(
                "RESERVE_2006_2009_BREACH: session_days contains sealed 2006-2009 Reserve days"
            )
    if int(train_end_day) > MODERN_RECENT_END_DAY:
        raise SurvivorshipMissingnessLeakError(
            f"CAL_STAGE2_LEAK: train_end_day={train_end_day} > authorized cutoff "
            f"{MODERN_RECENT_END_DAY}"
        )

    # Keep original dtype (e.g. FP32) without full-panel FP64 copy (saves 5.84 GiB @ N=15k!)
    coords = np.asarray(concept_coords_tnd)
    if coords.ndim != 3 or int(coords.shape[0]) != int(days.size):
        raise ValueError(
            f"Expected 3D (T={int(days.size)}, N, D) concept_coords_tnd; got {tuple(coords.shape)}"
        )
    n_assets = int(coords.shape[1])
    dim = int(coords.shape[2])
    act = _validate_bool_mask_2d(
        active_mask_tn, expected_shape=(int(days.size), n_assets), name="active_mask_tn"
    )
    canon = _canonical_asset_order(asset_ids, n_assets)
    order = canon[0] if canon is not None else None
    protos = _deterministic_unit_prototypes(int(g_clusters), dim, int(seed))

    eff_end = min(int(train_end_day), MODERN_RECENT_END_DAY)
    keep_t = ((days >= MODERN_EARLY_START_DAY) & (days <= min(MODERN_EARLY_END_DAY, eff_end))) | (
        (days >= MODERN_RECENT_START_DAY) & (days <= eff_end)
    )
    keep_indices = np.flatnonzero(keep_t)
    if keep_indices.size == 0:
        return protos

    g_c = int(g_clusters)
    # Count valid unit-norm train points first (`O(T*N)` streaming, 0 full-panel FP64 copy!)
    n_valid_tot = 0
    for t_idx in keep_indices.tolist():
        act_t = act[t_idx] if order is None else act[t_idx, order]
        if not np.any(act_t):
            continue
        row_t = coords[t_idx] if order is None else coords[t_idx, order]
        pts_t = np.asarray(row_t[act_t], dtype=np.float64)
        norms_t = np.linalg.norm(pts_t, axis=1)
        n_valid_tot += int(np.sum(np.all(np.isfinite(pts_t), axis=1) & (norms_t > 1e-8)))
    if n_valid_tot < g_c:
        return protos

    # Stream spherical k-means over train sessions (`< 4 MiB` @ N=15k, exact `B01` invariant!)
    for _ in range(int(n_iters)):
        sum_g = np.zeros((g_c, dim), dtype=np.float64)
        cnt_g = np.zeros((g_c,), dtype=np.int64)
        for t_idx in keep_indices.tolist():
            act_t = act[t_idx] if order is None else act[t_idx, order]
            if not np.any(act_t):
                continue
            row_t = coords[t_idx] if order is None else coords[t_idx, order]
            pts_t = np.asarray(row_t[act_t], dtype=np.float64)
            norms_t = np.linalg.norm(pts_t, axis=1, keepdims=True)
            ok_t = np.all(np.isfinite(pts_t), axis=1) & (norms_t[:, 0] > 1e-8)
            if not np.any(ok_t):
                continue
            u_t = pts_t[ok_t] / norms_t[ok_t]  # [N_ok, dim]
            assign_t = np.argmax(u_t @ protos.T, axis=1)  # [N_ok]
            one_hot = np.zeros((u_t.shape[0], g_c), dtype=np.float64)
            one_hot[np.arange(u_t.shape[0], dtype=np.int64), assign_t] = 1.0
            sum_g += one_hot.T @ u_t
            cnt_g += np.sum(one_hot, axis=0).astype(np.int64)
        new_p = protos.copy()
        for g in range(g_c):
            if cnt_g[g] > 0:
                nrm = float(np.linalg.norm(sum_g[g]))
                if nrm > 1e-8:
                    new_p[g] = sum_g[g] / nrm
        protos = new_p
    return protos


def _compute_endogenous_loo_factors_fp64(
    r_ok: np.ndarray,
    r1_z: np.ndarray,
    r_oc_z: np.ndarray,
    r_gap_z: np.ndarray,
    w_sqrt_adv: np.ndarray,
    low_v: np.ndarray,
    hi_v: np.ndarray,
    sml_m: np.ndarray,
    big_m: np.ndarray,
    val_m: np.ndarray,
    gro_m: np.ndarray,
) -> np.ndarray:
    """Exact `O(N)` leave-one-out endogenous 8-factor matrix `[N, 8]` (`0-bit` self-exclusion)."""
    r_ok_f = r_ok.astype(np.float64)
    c_all = _exclusive_sum_axis0_fp64(r_ok_f)
    has_all = c_all > 0.0

    f0_den = _exclusive_sum_axis0_fp64(w_sqrt_adv)
    f0_num = _exclusive_sum_axis0_fp64(w_sqrt_adv * r1_z)
    f0_loo = np.where(f0_den > 1e-12, f0_num / np.where(f0_den > 1e-12, f0_den, 1.0), 0.0)

    def _loo_spread(pos_mask: np.ndarray, neg_mask: np.ndarray) -> np.ndarray:
        pm = pos_mask.astype(np.float64)
        nm = neg_mask.astype(np.float64)
        cp = _exclusive_sum_axis0_fp64(pm)
        cn = _exclusive_sum_axis0_fp64(nm)
        mp = np.where(
            cp > 0.0, _exclusive_sum_axis0_fp64(pm * r1_z) / np.where(cp > 0.0, cp, 1.0), 0.0
        )
        mn = np.where(
            cn > 0.0, _exclusive_sum_axis0_fp64(nm * r1_z) / np.where(cn > 0.0, cn, 1.0), 0.0
        )
        return mp - mn

    f1_loo = _loo_spread(low_v, hi_v)
    f2_loo = np.where(
        has_all,
        _exclusive_sum_axis0_fp64(r_ok_f * (r_oc_z - r_gap_z)) / np.where(has_all, c_all, 1.0),
        0.0,
    )
    sum_r1 = _exclusive_sum_axis0_fp64(r_ok_f * r1_z)
    sum_r1_sq = _exclusive_sum_axis0_fp64(r_ok_f * (r1_z * r1_z))
    has_2 = c_all >= 2.0
    mu_loo = np.where(has_2, sum_r1 / np.where(has_2, c_all, 1.0), 0.0)
    var_loo = np.where(
        has_2,
        np.maximum(sum_r1_sq / np.where(has_2, c_all, 1.0) - mu_loo * mu_loo, 0.0),
        0.0,
    )
    f3_loo = -np.sqrt(var_loo)
    f4_loo = np.where(
        has_all,
        _exclusive_sum_axis0_fp64(r_ok_f * r_gap_z) / np.where(has_all, c_all, 1.0),
        0.0,
    )
    f5_loo = np.where(
        has_all,
        _exclusive_sum_axis0_fp64(r_ok_f * np.sign(r1_z) * (r1_z * r1_z))
        / np.where(has_all, c_all, 1.0),
        0.0,
    )
    f6_loo = _loo_spread(sml_m, big_m)
    f7_loo = _loo_spread(val_m, gro_m)
    return np.column_stack((f0_loo, f1_loo, f2_loo, f3_loo, f4_loo, f5_loo, f6_loo, f7_loo))


def _compute_endogenous_loo_spillover_fp64(
    base_n: np.ndarray,
    today_r1_n: np.ndarray,
    today_beff_n8: np.ndarray,
    f_loo_std_n8: np.ndarray,
    soft_p_ng: np.ndarray,
    leader_w_n: np.ndarray,
    valid_mask_n: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact `O(N * G)` endogenous-residual LOO spillover (`0-bit` `d(LOO_i)/d(r_i) == 0`)."""
    val0_in = base_n + today_r1_n
    lw = np.asarray(leader_w_n, dtype=np.float64).reshape(-1)
    vm = np.asarray(valid_mask_n, dtype=bool).reshape(-1)
    ok_ret = vm & np.isfinite(val0_in) & np.isfinite(lw) & (lw >= 0.0)
    lw_c = np.where(ok_ret, lw, 0.0)
    p_ok = np.where(np.isfinite(soft_p_ng), np.maximum(soft_p_ng, 0.0), 0.0)

    w_eff = lw_c[:, None] * p_ok  # [N, G]
    loo_den = _exclusive_sum_axis0_fp64(w_eff)  # [N, G]
    has_peers = loo_den > 0.0
    p_avail = np.where(has_peers, p_ok, 0.0)
    p_avail_sum = np.sum(p_avail, axis=1)  # [N]
    peer_ok = vm & (p_avail_sum > 1e-12)
    p_norm = np.where(peer_ok[:, None], p_avail / np.where(peer_ok, p_avail_sum, 1.0)[:, None], 0.0)
    inv_den = np.where(has_peers, 1.0 / np.where(has_peers, loo_den, 1.0), 0.0)
    q_ng = p_norm * inv_den  # [N, G]

    v0_c = np.where(ok_ret, val0_in, 0.0)
    out = np.sum(q_ng * _exclusive_sum_axis0_fp64(w_eff * v0_c[:, None]), axis=1)
    for m_idx in range(8):
        bm = np.where(ok_ret, today_beff_n8[:, m_idx], 0.0)
        if np.any(bm != 0.0):
            loo_bm = np.sum(q_ng * _exclusive_sum_axis0_fp64(w_eff * bm[:, None]), axis=1)
            out = out - loo_bm * f_loo_std_n8[:, m_idx]
    return np.where(peer_ok, out, 0.0), peer_ok


# ---------------------------------------------------------------------------
# 7. Unified Extractor (`SCR-V15` + `Sym-ChA-v2` + `charts[N, 8]` + `A16/A17/A18`)
# ---------------------------------------------------------------------------


class Wave3CSymmetricSectorAndSignalsExtractor:
    """Unified Wave 3C 100%-`INV-85-R2`-symmetric feature, sector, & peer-graph extractor.

    Guarantees:
    - Exact `0-ULP` OFF when `config.enabled=False` (empty extra arrays, zero mutation).
    - Strict prefix-truncation causality (`max_abs_diff == 0.0` for all `t <= T_cut`).
    - Exact storage-order permutation invariance (`0-byte` `B01` when `asset_ids` is supplied).
    - Zero `[N, N]` matrices (`O(N * W^2 + N * G + D * N log N)` with deterministic mergesort
      Blom midranks, scaling cleanly to `N = 15,000`).
    - Strict `0`-XOR Channel-B isolation (`rel_chb` never feeds back into Channel-A tensors).
    - Hard state resets on every `raw_gap > 30` calendar discontinuity (e.g., `2005 -> 2010`
      Reserve gap) while preserving continuous warmup across consecutive trading weeks
      (`train -> cal_stage2 -> cal_rl -> dev`).
    """

    def __init__(self, config: Wave3CSignalBundleConfig | None = None) -> None:
        self.config = config if config is not None else Wave3CSignalBundleConfig()

    def extract_panel(
        self,
        *,
        open_adj: np.ndarray,
        high_adj: np.ndarray,
        low_adj: np.ndarray,
        close_adj: np.ndarray,
        dollar_vol_raw: np.ndarray,
        active_mask: np.ndarray,
        session_days: Sequence[int] | np.ndarray,
        macro_factors_t8: np.ndarray | None = None,
        frozen_prototypes: np.ndarray | None = None,
        source_names_audit: Sequence[str] | None = None,
        exchange_values_audit: Sequence[str] | None = None,
        asset_ids: Sequence[int] | np.ndarray | None = None,
    ) -> Wave3CSignalBundleResult:
        """Compute all Wave 3C symmetric sector, company-type, OHLCV-v2, chart, & LOO signals."""
        # 1) Fail-closed date, Mode-B, Discovery, Reserve, & provenance seals BEFORE materializing
        #    any OHLCV/mask array (zero array access on breached inputs!).
        days = _validate_epoch_days_1d(session_days, name="session_days")
        t_len = int(days.size)
        if t_len > 0:
            if np.any(np.diff(days) <= 0):
                raise ValueError("session_days must be strictly increasing UTC epoch days")
            max_day = int(np.max(days))
            if max_day >= MODE_B_EPOCH_DAY:
                raise SurvivorshipMissingnessLeakError(
                    f"MODE_B_SEAL_BREACH: max_day={max_day} >= {MODE_B_EPOCH_DAY}"
                )
            disc_cap = min(int(self.config.max_allowed_epoch_day), DEV_END_DAY)
            if max_day > disc_cap:
                raise SurvivorshipMissingnessLeakError(
                    f"DISCOVERY_SEAL_BREACH: max_day={max_day} > {disc_cap}"
                )
            if bool(
                np.any((days >= RESERVE_2006_2009_START_DAY) & (days <= RESERVE_2006_2009_END_DAY))
            ):
                raise SurvivorshipMissingnessLeakError(
                    "RESERVE_2006_2009_BREACH: session_days contains sealed 2006-2009 Reserve days"
                )
            if self.config.enforce_calendar_allowlist:
                if not self.config.calendar.enabled:
                    raise ValueError(
                        "CALENDAR_ALLOWLIST_DISABLED: disabled calendar cannot enforce allowlist"
                    )
                cal_chk = segment_multi_era_calendar(
                    days, entry_lag=0, holding_sessions=1, config=self.config.calendar
                )
                bad_pos = [i for i, r in enumerate(cal_chk.roles) if r == "excluded"]
                if bad_pos:
                    sample_days = [int(days[i]) for i in bad_pos[:5]]
                    raise SurvivorshipMissingnessLeakError(
                        f"CALENDAR_ALLOWLIST_BREACH: {len(bad_pos)} session_days outside "
                        f"authorized calendar allowlist (sample={sample_days})"
                    )
        elif self.config.enforce_calendar_allowlist and not self.config.calendar.enabled:
            raise ValueError(
                "CALENDAR_ALLOWLIST_DISABLED: disabled calendar cannot enforce allowlist"
            )

        # Fail-closed `INV-85-R2` hard-ban source check BEFORE array materialization
        # (runs UNCONDITIONALLY whenever provenance is declared, even when `cfg.enabled=False`!)
        if source_names_audit is not None:
            assert_no_banned_survivorship_sources(
                source_names_audit,
                exchange_values=exchange_values_audit,
                enabled=True,
            )
        elif exchange_values_audit is not None:
            _, ex_viol = _check_exchange_values_for_amex(exchange_values_audit)
            if ex_viol:
                raise SurvivorshipMissingnessLeakError(
                    "INV85_R2_BANNED_SOURCE_VETO: " + "; ".join(ex_viol[:12])
                )

        # 2) Materialize and validate OHLCV + strict boolean/binary `active_mask` + `asset_ids`
        for arr_name, arr_in in (
            ("open_adj", open_adj),
            ("high_adj", high_adj),
            ("low_adj", low_adj),
            ("close_adj", close_adj),
            ("dollar_vol_raw", dollar_vol_raw),
        ):
            if isinstance(arr_in, np.ma.MaskedArray):
                raise TypeError(f"{arr_name} must be an unmasked array, not np.ma.MaskedArray")
        op = np.asarray(open_adj, dtype=np.float64)
        hi = np.asarray(high_adj, dtype=np.float64)
        lo = np.asarray(low_adj, dtype=np.float64)
        cl = np.asarray(close_adj, dtype=np.float64)
        dv = np.asarray(dollar_vol_raw, dtype=np.float64)

        if op.ndim != 2 or int(op.shape[0]) != t_len:
            raise ValueError(f"Expected 2D (T={t_len}, N) OHLC arrays; got {tuple(op.shape)}")
        n_assets = int(op.shape[1])
        act = _validate_bool_mask_2d(
            active_mask, expected_shape=(t_len, n_assets), name="active_mask"
        )
        for name, arr in (
            ("high_adj", hi),
            ("low_adj", lo),
            ("close_adj", cl),
            ("dollar_vol_raw", dv),
        ):
            if tuple(arr.shape) != (t_len, n_assets):
                raise ValueError(f"{name} shape {tuple(arr.shape)} != expected {(t_len, n_assets)}")

        canon = _canonical_asset_order(asset_ids, n_assets)
        inv_order: np.ndarray | None = None
        if canon is not None:
            order, inv_order = canon
            if self.config.enabled and n_assets > 0:
                op = op[:, order]
                hi = hi[:, order]
                lo = lo[:, order]
                cl = cl[:, order]
                dv = dv[:, order]
                act = act[:, order]

        cfg = self.config
        scr = cfg.scr
        g_c = int(scr.g_clusters)
        k_rmt = int(scr.k_rmt)
        d_sec = int(scr.sector_key_dim)
        rel_names = REL_CHA_ALL_NAMES if cfg.enable_a18_levy_area else REL_CHA_CORE_NAMES

        # Exact `0-ULP` OFF pass-through
        if not cfg.enabled:
            return Wave3CSignalBundleResult(
                enabled=False,
                n_sessions=t_len,
                n_assets=n_assets,
                b_macro=np.zeros((t_len, n_assets, 0), dtype=np.float32),
                u_rmt=np.zeros((t_len, n_assets, 0), dtype=np.float32),
                soft_clusters=np.zeros((t_len, n_assets, 0), dtype=np.float32),
                company_type=np.zeros((t_len, n_assets, 0), dtype=np.float32),
                exposures_6=np.zeros((t_len, n_assets, 0), dtype=np.float32),
                exposures_12=np.zeros((t_len, n_assets, 0), dtype=np.float32),
                rmt_loadings_5=np.zeros((t_len, n_assets, 0), dtype=np.float32),
                sector_key=np.zeros((t_len, n_assets, 0), dtype=np.float32),
                sym_cha_v2_extra=np.zeros((t_len, n_assets, 0), dtype=np.float32),
                charts_geom_8=np.zeros((t_len, n_assets, 0), dtype=np.float32),
                charts_mod_mask=np.zeros((t_len, n_assets), dtype=np.float32),
                amihud_21d_size_resid=np.zeros((t_len, n_assets), dtype=np.float32),
                rel_cha=np.zeros((t_len, n_assets, 0), dtype=np.float32),
                rel_chb=np.zeros((t_len, n_assets, 0), dtype=np.float32),
                is_segment_start=np.zeros((t_len,), dtype=bool),
                prototypes_final=np.zeros((0, 0), dtype=np.float64),
                company_type_names=(),
                sym_cha_v2_extra_names=(),
                charts_geom_8_names=(),
                rel_cha_names=(),
                rel_chb_names=(),
            )

        # Validate optional exogenous macro factors `[T, 8]`
        ext_macro: np.ndarray | None = None
        if macro_factors_t8 is not None:
            ext_macro = np.asarray(macro_factors_t8, dtype=np.float64)
            if (
                ext_macro.ndim != 2
                or int(ext_macro.shape[0]) != t_len
                or int(ext_macro.shape[1]) != 8
            ):
                raise ValueError(
                    f"macro_factors_t8 must have shape ({t_len}, 8); got {tuple(ext_macro.shape)}"
                )

        # Allocate outputs
        out_b_macro = np.zeros((t_len, n_assets, 8), dtype=np.float32)
        out_u_rmt = np.zeros((t_len, n_assets, k_rmt), dtype=np.float32)
        out_soft_p = np.zeros((t_len, n_assets, g_c), dtype=np.float32)
        out_ct = np.zeros((t_len, n_assets, len(COMPANY_TYPE_10_NAMES)), dtype=np.float32)
        out_exp6 = np.zeros((t_len, n_assets, 6), dtype=np.float32)
        out_exp12 = np.zeros((t_len, n_assets, 12), dtype=np.float32)
        out_rmt5 = np.zeros((t_len, n_assets, 5), dtype=np.float32)
        out_sec_key = np.zeros((t_len, n_assets, d_sec), dtype=np.float32)
        out_cha_v2 = np.zeros(
            (t_len, n_assets, len(SYM_CHA_V2_EXTRA_NAMES) if cfg.enable_sym_cha_v2 else 0),
            dtype=np.float32,
        )
        out_charts = np.zeros(
            (t_len, n_assets, len(CHARTS_GEOM_8_NAMES) if cfg.enable_charts_geom_8 else 0),
            dtype=np.float32,
        )
        out_charts_mask = np.zeros((t_len, n_assets), dtype=np.float32)
        out_ami_resid = np.zeros((t_len, n_assets), dtype=np.float32)
        out_rel_cha = np.zeros(
            (t_len, n_assets, len(rel_names) if cfg.enable_relational_a16_a17 else 0),
            dtype=np.float32,
        )
        out_rel_chb = np.zeros(
            (t_len, n_assets, len(REL_CHB_CONTAGION_NAMES) if cfg.enable_chb_contagion_2 else 0),
            dtype=np.float32,
        )
        is_seg_start = np.zeros((t_len,), dtype=bool)

        concept_dim = 8 + k_rmt
        if frozen_prototypes is not None:
            protos = np.asarray(frozen_prototypes, dtype=np.float64).copy()
            if tuple(protos.shape) != (g_c, concept_dim):
                raise ValueError(
                    f"frozen_prototypes shape {tuple(protos.shape)} != "
                    f"expected {(g_c, concept_dim)}"
                )
            if not np.all(np.isfinite(protos)):
                raise ValueError("frozen_prototypes must contain only finite values")
            p_norms = np.linalg.norm(protos, axis=1, keepdims=True)
            if np.any(p_norms <= 1e-12):
                raise ValueError("frozen_prototypes rows must have strictly positive L2 norm")
            protos = protos / p_norms
            protos_frozen = True
        else:
            protos = _deterministic_unit_prototypes(g_c, concept_dim, int(scr.seed))
            protos_frozen = False

        if t_len == 0 or n_assets == 0:
            return Wave3CSignalBundleResult(
                enabled=True,
                n_sessions=t_len,
                n_assets=n_assets,
                b_macro=out_b_macro,
                u_rmt=out_u_rmt,
                soft_clusters=out_soft_p,
                company_type=out_ct,
                exposures_6=out_exp6,
                exposures_12=out_exp12,
                rmt_loadings_5=out_rmt5,
                sector_key=out_sec_key,
                sym_cha_v2_extra=out_cha_v2,
                charts_geom_8=out_charts,
                charts_mod_mask=out_charts_mask,
                amihud_21d_size_resid=out_ami_resid,
                rel_cha=out_rel_cha,
                rel_chb=out_rel_chb,
                is_segment_start=is_seg_start,
                prototypes_final=protos,
                company_type_names=COMPANY_TYPE_10_NAMES,
                sym_cha_v2_extra_names=SYM_CHA_V2_EXTRA_NAMES if cfg.enable_sym_cha_v2 else (),
                charts_geom_8_names=CHARTS_GEOM_8_NAMES if cfg.enable_charts_geom_8 else (),
                rel_cha_names=rel_names if cfg.enable_relational_a16_a17 else (),
                rel_chb_names=REL_CHB_CONTAGION_NAMES if cfg.enable_chb_contagion_2 else (),
            )

        # Constants & deterministic projections
        eps = 1e-8
        gk_c = 2.0 * math.log(2.0) - 1.0
        pk_denom = 4.0 * math.log(2.0)
        yz_k = 0.34 / (1.34 + 22.0 / 20.0)
        bns_pi2 = 0.5 * math.pi
        w_macro = int(scr.w_macro)
        w_rmt = int(scr.w_rmt)
        decay_macro = 2.0 ** (-1.0 / float(scr.half_life_macro))
        w_sec_jl = _deterministic_so2_jl_matrix(concept_dim, d_sec, int(scr.seed))
        w_exp6_jl = _deterministic_so2_jl_matrix(12, 6, int(scr.seed) + 17)
        ffd_w = int(cfg.ffd_width)
        ffd_weights = (
            compute_centered_ffd_weights_fp64(float(cfg.ffd_d), ffd_w)
            if cfg.enable_sym_cha_v2
            else None
        )

        # Orthogonal discrete Legendre bases over 20 bars (`charts[N, 8]` slope & curvature)
        chart_w = 20
        u_grid = np.linspace(-1.0, 1.0, chart_w, dtype=np.float64)
        leg1 = u_grid / float(np.dot(u_grid, u_grid))  # orthogonal linear slope weights
        leg2_raw = u_grid * u_grid - float(np.mean(u_grid * u_grid))
        leg2 = leg2_raw / float(
            np.dot(leg2_raw, leg2_raw)
        )  # orthogonal quadratic curvature weights
        # Precompute 32d non-DC DFT normalizer (`16` non-DC frequency bins -> `log(16)`)
        fft_w = 32
        log_16 = math.log(16.0)

        # Fixed-width history buffers (all hard-reset cleanly on `raw_gap > 30`!)
        hist_r_macro = np.zeros((w_macro, n_assets), dtype=np.float64)
        hist_v_macro = np.zeros((w_macro, n_assets), dtype=bool)
        hist_f_macro = np.zeros((w_macro, 8), dtype=np.float64)
        hist_f_rms = np.zeros((252, 8), dtype=np.float64)
        hist_f_rms_cnt = 0

        hist_close_ffd = np.full((ffd_w, n_assets), np.nan, dtype=np.float64)
        hist_r1_32 = np.zeros((fft_w, n_assets), dtype=np.float64)
        hist_r1_ok_32 = np.zeros((fft_w, n_assets), dtype=bool)
        hist_close_11 = np.full((11, n_assets), np.nan, dtype=np.float64)

        # 20-bar candle geometry rings (`charts[N, 8]`)
        hist_body_20 = np.zeros((chart_w, n_assets), dtype=np.float64)
        hist_wick_20 = np.zeros((chart_w, n_assets), dtype=np.float64)
        hist_maru_20 = np.zeros((chart_w, n_assets), dtype=np.float64)
        hist_doji_20 = np.zeros((chart_w, n_assets), dtype=np.float64)
        hist_midb_20 = np.zeros((chart_w, n_assets), dtype=np.float64)
        hist_geom_ok_20 = np.zeros((chart_w, n_assets), dtype=bool)
        hist_close_20 = np.full((chart_w, n_assets), np.nan, dtype=np.float64)
        hist_dldv_20 = np.zeros((chart_w, n_assets), dtype=np.float64)
        hist_r1_20 = np.zeros((chart_w, n_assets), dtype=np.float64)
        hist_vp_ok_20 = np.zeros((chart_w, n_assets), dtype=bool)

        # Streaming O(1) rings for OHLCV-v2 & Company-Type & Ch-B Contagion
        ring_dv_21 = _FixedSumRing(21, n_assets, refresh_every=1)
        ring_ami_21 = _FixedSumRing(21, n_assets)
        ring_r_oc_5 = _FixedSumRing(5, n_assets)
        ring_r_oc_21 = _FixedSumRing(21, n_assets)
        ring_r_oc2_21 = _FixedSumRing(21, n_assets)
        ring_r_gap_21 = _FixedSumRing(21, n_assets)
        ring_r_gap2_21 = _FixedSumRing(21, n_assets)
        ring_r_oc_63 = _FixedSumRing(63, n_assets)
        ring_r_oc2_63 = _FixedSumRing(63, n_assets)
        ring_r_gap_63 = _FixedSumRing(63, n_assets)
        ring_r_gap2_63 = _FixedSumRing(63, n_assets)
        ring_cmf_num_5 = _FixedSumRing(5, n_assets)
        ring_cmf_den_5 = _FixedSumRing(5, n_assets)
        ring_pk_5 = _FixedSumRing(5, n_assets)
        ring_r1_5 = _FixedSumRing(5, n_assets)
        ring_r1_sq_5 = _FixedSumRing(5, n_assets)
        ring_r1_21 = _FixedSumRing(21, n_assets)
        ring_r1_sq_21 = _FixedSumRing(21, n_assets)
        ring_r1_up2_21 = _FixedSumRing(21, n_assets)
        ring_r1_dn2_21 = _FixedSumRing(21, n_assets)
        ring_gk_21 = _FixedSumRing(21, n_assets)
        ring_rs_21 = _FixedSumRing(21, n_assets)
        ring_r1_abs_10 = _FixedSumRing(10, n_assets)
        ring_r5_21 = _FixedSumRing(21, n_assets)
        ring_r5_sq_21 = _FixedSumRing(21, n_assets)
        ring_r1_sq_63 = _FixedSumRing(63, n_assets)
        ring_bipow_62 = _FixedSumRing(62, n_assets)
        ring_resid_5 = _FixedSumRing(5, n_assets)
        ring_resid_21 = _FixedSumRing(21, n_assets)
        ring_cl_disp_63 = _FixedSumRing(63, g_c)
        ext_hi_252 = _FixedExtremumRing(252, n_assets, mode="max", block_size=16)
        levy_leader = SlidingLevyAreaFP64(int(cfg.levy_window), n_assets, refresh_every=1)

        all_rings = (
            ring_dv_21,
            ring_ami_21,
            ring_r_oc_5,
            ring_r_oc_21,
            ring_r_oc2_21,
            ring_r_gap_21,
            ring_r_gap2_21,
            ring_r_oc_63,
            ring_r_oc2_63,
            ring_r_gap_63,
            ring_r_gap2_63,
            ring_cmf_num_5,
            ring_cmf_den_5,
            ring_pk_5,
            ring_r1_5,
            ring_r1_sq_5,
            ring_r1_21,
            ring_r1_sq_21,
            ring_r1_up2_21,
            ring_r1_dn2_21,
            ring_gk_21,
            ring_rs_21,
            ring_r1_abs_10,
            ring_r5_21,
            ring_r5_sq_21,
            ring_r1_sq_63,
            ring_bipow_62,
            ring_resid_5,
            ring_resid_21,
            ring_cl_disp_63,
        )

        # Strictly lagged (`<= t-1`) states
        prev_valid = np.zeros((n_assets,), dtype=bool)
        prev_cl = np.full((n_assets,), np.nan, dtype=np.float64)
        prev_ldv = np.full((n_assets,), np.nan, dtype=np.float64)
        prev_r1 = np.full((n_assets,), np.nan, dtype=np.float64)
        prev_r1_ok = np.zeros((n_assets,), dtype=bool)
        age_sessions = np.zeros((n_assets,), dtype=np.int32)
        last_valid_loc = np.full((n_assets,), -1, dtype=np.int32)
        lag_adv_21 = np.full((n_assets,), np.nan, dtype=np.float64)
        lag_yz_21 = np.full((n_assets,), 0.02, dtype=np.float64)
        lag_hi_252 = np.full((n_assets,), np.nan, dtype=np.float64)
        lag_u_rmt = np.zeros((n_assets, k_rmt), dtype=np.float64)
        lag_u_rmt_elig = np.zeros((n_assets,), dtype=bool)
        lag_ct_gap_var63 = np.full((n_assets,), np.nan, dtype=np.float64)
        lag_ct_oc_var63 = np.full((n_assets,), np.nan, dtype=np.float64)
        lag_ct_jump63 = np.full((n_assets,), np.nan, dtype=np.float64)
        lag_cl_disp_63 = np.full((g_c,), np.nan, dtype=np.float64)

        seg_loc = 0
        macro_buf_len = 0

        def _reset_all_states() -> None:
            nonlocal seg_loc, macro_buf_len, hist_f_rms_cnt
            for rg in all_rings:
                rg.reset()
            ext_hi_252.reset()
            levy_leader.reset()
            hist_r_macro.fill(0.0)
            hist_v_macro.fill(False)
            hist_f_macro.fill(0.0)
            hist_f_rms.fill(0.0)
            hist_f_rms_cnt = 0
            hist_close_ffd.fill(np.nan)
            hist_r1_32.fill(0.0)
            hist_r1_ok_32.fill(False)
            hist_close_11.fill(np.nan)
            hist_body_20.fill(0.0)
            hist_wick_20.fill(0.0)
            hist_maru_20.fill(0.0)
            hist_doji_20.fill(0.0)
            hist_midb_20.fill(0.0)
            hist_geom_ok_20.fill(False)
            hist_close_20.fill(np.nan)
            hist_dldv_20.fill(0.0)
            hist_r1_20.fill(0.0)
            hist_vp_ok_20.fill(False)
            prev_valid.fill(False)
            prev_cl.fill(np.nan)
            prev_ldv.fill(np.nan)
            prev_r1.fill(np.nan)
            prev_r1_ok.fill(False)
            lag_adv_21.fill(np.nan)
            lag_yz_21.fill(0.02)
            lag_hi_252.fill(np.nan)
            age_sessions.fill(0)
            last_valid_loc.fill(-1)
            lag_u_rmt.fill(0.0)
            lag_u_rmt_elig.fill(False)
            lag_ct_gap_var63.fill(np.nan)
            lag_ct_oc_var63.fill(np.nan)
            lag_ct_jump63.fill(np.nan)
            lag_cl_disp_63.fill(np.nan)
            if not protos_frozen:
                protos[:] = _deterministic_unit_prototypes(g_c, concept_dim, int(scr.seed))
            seg_loc = 0
            macro_buf_len = 0

        for t in range(t_len):
            day_t = int(days[t])
            if t == 0 or (day_t - int(days[t - 1])) > int(cfg.gap_reset_days):
                is_seg_start[t] = True
                if t > 0:
                    _reset_all_states()

            # 0) Strictly sanitized OHLCV at session t
            o_t = op[t]
            h_t = hi[t]
            l_t = lo[t]
            c_t = cl[t]
            dv_t = dv[t]
            valid = (
                act[t]
                & np.isfinite(o_t)
                & np.isfinite(h_t)
                & np.isfinite(l_t)
                & np.isfinite(c_t)
                & (o_t > eps)
                & (h_t > eps)
                & (l_t > eps)
                & (c_t > eps)
            )
            o_s = np.where(valid, o_t, 1.0)
            c_s = np.where(valid, c_t, 1.0)
            h_s = np.maximum(np.where(valid, h_t, 1.0), np.maximum(o_s, c_s))
            l_s = np.minimum(np.where(valid, l_t, 1.0), np.minimum(o_s, c_s))
            dv_ok = valid & np.isfinite(dv_t) & (dv_t >= 0.0)
            dv_pos = np.where(dv_ok, np.maximum(dv_t, 0.0), 0.0)
            ldv_t = np.where(dv_ok, np.log1p(dv_pos), 0.0)

            # ---------------------------------------------------------------
            # A) Tier 1A + Tier 2 Structural Coordinates Strictly on `<= t-1`!
            # ---------------------------------------------------------------
            # Strictly lagged `<= t-1` structural mask (`hist_elig`) has ZERO dependence on
            # current-bar `valid[t]` (keeps 1d-to-w_macro halt resumptions warm while excluding
            # long-delisted zombies); current-bar `valid` masks ONLY final emission!
            hist_elig = (last_valid_loc >= 0) & ((seg_loc - last_valid_loc) <= w_macro)
            b_macro_t = np.zeros((n_assets, 8), dtype=np.float64)
            b_macro_t[:, 0] = 1.0
            factor_r2_63 = np.zeros((n_assets,), dtype=np.float64)
            idio_vol_63 = np.full((n_assets,), 0.015, dtype=np.float64)
            u_rmt_t = np.zeros((n_assets, k_rmt), dtype=np.float64)
            u_elig_t = np.zeros((n_assets,), dtype=bool)
            rect_u_rec = np.zeros((n_assets, int(scr.k_rect_leadlag)), dtype=np.float64)
            rect_s_ll = np.zeros((int(scr.k_rect_leadlag),), dtype=np.float64)
            rect_v_tx = np.zeros((n_assets, int(scr.k_rect_leadlag)), dtype=np.float64)

            if scr.enabled and macro_buf_len >= int(scr.min_obs_macro):
                m_b = min(macro_buf_len, w_macro)
                # Extract chronological window `s in [t - m_b .. t - 1]`
                if macro_buf_len >= w_macro:
                    start_m = seg_loc % w_macro
                    idx_m = (start_m + np.arange(w_macro, dtype=np.int64)) % w_macro
                else:
                    idx_m = np.arange(m_b, dtype=np.int64)
                r_win = hist_r_macro[idx_m]  # [m_b, N]
                v_win = hist_v_macro[idx_m]  # [m_b, N]
                f_win = hist_f_macro[idx_m]  # [m_b, 8]

                # Causal RMS scaling of F_macro strictly on `<= t-1`
                # Dimensionless regression `(r / sigma_f0) ~ (f / f_rms) @ B_macro` ensures:
                # - `B_macro[:, 0]` is exact dimensionless CAPM market beta (~1.0 avg, -3.0 SQQQ),
                # - `B_macro[:, 1..7]` are dimensionless O(1) sensitivities in market-vol units,
                # - `prior_vec = [1, 0..0]` & `ridge_macro = 4.0 * I_8` are dimensionally exact!
                n_rms = min(hist_f_rms_cnt, 252)
                f_rms = np.sqrt(np.mean(hist_f_rms[:n_rms] ** 2, axis=0) + 1e-12)  # [8]
                sigma_f0 = max(float(f_rms[0]), 1e-4)
                f_std = np.clip(f_win / np.maximum(f_rms[None, :], 1e-6), -6.0, 6.0)  # [m_b, 8]
                r_scaled = r_win / sigma_f0  # [m_b, N] dimensionless in market-vol units

                # Exponential decay weights (`alpha_s = 2^{-(m_b - 1 - k)/half_life}`)
                ages = np.arange(m_b - 1, -1, -1, dtype=np.float64)
                alpha_w = decay_macro**ages  # [m_b]
                alpha_w = alpha_w * (float(m_b) / max(float(np.sum(alpha_w)), 1e-12))

                v_f = v_win.astype(np.float64)
                n_obs_n = np.sum(v_f, axis=0)  # [N]
                complete_n = hist_elig & (n_obs_n >= float(m_b))
                partial_n = hist_elig & (~complete_n) & (n_obs_n >= float(scr.min_obs_macro))

                # Prior `[1, 0, ..., 0]` with ridge regularization `lambda_B * I_8`
                prior_vec = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
                lam_eye = float(scr.ridge_macro) * np.eye(8, dtype=np.float64)

                # Fast shared 8x8 solve for complete-window assets (`~96%` in 1 GEMM!)
                if np.any(complete_n):
                    fw = f_std * alpha_w[:, None]  # [m_b, 8]
                    gram8 = fw.T @ f_std + lam_eye  # [8, 8]
                    rhs8 = (
                        fw.T @ r_scaled[:, complete_n] + float(scr.ridge_macro) * prior_vec[:, None]
                    )
                    beta_comp = np.linalg.solve(gram8, rhs8).T  # [N_comp, 8]
                    b_macro_t[complete_n] = np.clip(beta_comp, -5.0, 5.0)

                # Masked per-asset ridge + EB shrinkage for partial-history IPO/resumed assets
                if np.any(partial_n):
                    p_indices = np.flatnonzero(partial_n)
                    for idx_a in p_indices.tolist():
                        vi = v_f[:, idx_a]
                        wi = alpha_w * vi
                        fw_i = f_std * wi[:, None]
                        g_i = fw_i.T @ f_std + lam_eye
                        rhs_i = fw_i.T @ r_scaled[:, idx_a] + float(scr.ridge_macro) * prior_vec
                        b_raw = np.clip(np.linalg.solve(g_i, rhs_i), -5.0, 5.0)
                        kappa = float(n_obs_n[idx_a]) / (
                            float(n_obs_n[idx_a]) + float(scr.eb_shrink_n0)
                        )
                        b_macro_t[idx_a] = kappa * b_raw + (1.0 - kappa) * prior_vec

                # Macro pre-residualization on trailing `W_rmt = 63` sessions (`HIST` Step 1!)
                m_r = min(m_b, w_rmt)
                r_r = r_win[-m_r:, :]  # [m_r, N]
                v_r = v_win[-m_r:, :]  # [m_r, N]
                f_r = f_std[-m_r:, :]  # [m_r, 8]
                fitted_r = sigma_f0 * (f_r @ b_macro_t.T)  # [m_r, N] back in raw return units
                e_r = np.where(v_r, r_r - fitted_r, 0.0)

                # Compute causal `ct_factor_r2_63d` & `ct_idio_vol_level_63d` strictly from `<= t-1`
                vf_r = v_r.astype(np.float64)
                cnt_r = np.sum(vf_r, axis=0)
                ok_r63 = hist_elig & (cnt_r >= float(scr.min_obs_rmt))
                if np.any(ok_r63):
                    c_ok = np.maximum(cnt_r[ok_r63], 1.0)
                    r_ok_m = np.where(v_r[:, ok_r63], r_r[:, ok_r63], 0.0)
                    e_ok_m = e_r[:, ok_r63]
                    mu_r = np.sum(r_ok_m, axis=0, keepdims=True) / c_ok[None, :]
                    mu_e = np.sum(e_ok_m, axis=0, keepdims=True) / c_ok[None, :]
                    var_r = np.sum(((r_ok_m - mu_r) * vf_r[:, ok_r63]) ** 2, axis=0) / np.maximum(
                        c_ok - 1.0, 1.0
                    )
                    var_e = np.sum(((e_ok_m - mu_e) * vf_r[:, ok_r63]) ** 2, axis=0) / np.maximum(
                        c_ok - 1.0, 1.0
                    )
                    has_var_r = var_r > 1e-12
                    factor_r2_63[ok_r63] = np.where(
                        has_var_r,
                        np.clip(1.0 - var_e / np.where(has_var_r, var_r, 1.0), 0.0, 1.0),
                        0.0,
                    )
                    idio_vol_63[ok_r63] = np.sqrt(np.maximum(var_e, 0.0))

                # Dual-Gram `63 x 63` RMT + 8x8 Procrustes (`O(N * W^2)`, ZERO `N x N`!)
                if m_r >= int(scr.min_obs_rmt):
                    u_rmt_t, u_elig_t = _compute_dual_gram_rmt_fp64(
                        e_r,
                        v_r,
                        k_rmt=k_rmt,
                        min_obs_rmt=int(scr.min_obs_rmt),
                        prev_u_nk=lag_u_rmt if np.any(lag_u_rmt_elig) else None,
                        prev_active_n=lag_u_rmt_elig if np.any(lag_u_rmt_elig) else None,
                    )
                    # Fit low-rank rectangular lag-1 lead-lag operator (`<= t-1`)
                    if cfg.enable_relational_a16_a17:
                        rect_u_rec, rect_s_ll, rect_v_tx = _compute_rect_leadlag_operator_fp64(
                            e_r,
                            v_r,
                            k_ll=int(scr.k_rect_leadlag),
                            min_obs=int(scr.min_obs_rmt),
                        )

            # Soft or Hard Cluster Simplex `P_{t-1} in Delta^{G-1}` (`K=16` default!)
            concept_raw = np.concatenate([b_macro_t, u_rmt_t], axis=1)  # [N, 8 + K_rmt]
            concept_blom = np.zeros((n_assets, concept_dim), dtype=np.float64)
            for j in range(concept_dim):
                concept_blom[:, j] = blom_rank_gauss_full_n_tie_safe_1d(
                    concept_raw[:, j], hist_elig, alpha=cfg.blom_alpha
                )
            c_norms = np.linalg.norm(concept_blom, axis=1, keepdims=True)
            has_coord = hist_elig & (c_norms[:, 0] > 1e-8)
            e_sphere = np.where(
                has_coord[:, None],
                concept_blom / np.where(has_coord[:, None], c_norms, 1.0),
                0.0,
            )  # [N, 16] on S^{15}

            logits_g = (e_sphere @ protos.T) / float(scr.cluster_temp)  # [N, G]
            logits_g = logits_g - np.max(logits_g, axis=1, keepdims=True)
            exp_g = np.exp(np.clip(logits_g, -40.0, 0.0))
            soft_p_t = exp_g / np.maximum(np.sum(exp_g, axis=1, keepdims=True), 1e-12)
            # Uniform fallback on valid assets with zero coordinates (warmup days)
            soft_p_t = np.where(has_coord[:, None], soft_p_t, 1.0 / float(g_c))
            if scr.cluster_mode == "hard":
                hard_idx = np.argmax(soft_p_t, axis=1)
                hard_p = np.zeros((n_assets, g_c), dtype=np.float64)
                hard_p[np.arange(n_assets, dtype=np.int64), hard_idx] = 1.0
                p_cluster_t = np.where(valid[:, None], hard_p, 0.0)
            else:
                p_cluster_t = np.where(valid[:, None], soft_p_t, 0.0)

            # Causal online damped spherical prototype update strictly on `<= t-1` `has_coord`!
            # In Discovery, cap online prototype updates unconditionally at `17149` (`train` end).
            eff_proto_end = (
                MODERN_RECENT_END_DAY
                if scr.prototype_fit_end_day is None
                else min(int(scr.prototype_fit_end_day), MODERN_RECENT_END_DAY)
            )
            can_update_proto = (
                (not protos_frozen) and (day_t <= eff_proto_end) and int(np.sum(has_coord)) >= g_c
            )
            if can_update_proto:
                # Soft-assignment mean in FP64 (100% asset-order invariant!)
                p_for_u = np.where(has_coord[:, None], soft_p_t, 0.0)
                w_sum_g = np.sum(p_for_u, axis=0)  # [G]
                target_g = p_for_u.T @ e_sphere  # [G, 16]
                lr_p = float(scr.prototype_online_lr)
                for g_i in range(g_c):
                    if w_sum_g[g_i] > 1e-6:
                        cand = (1.0 - lr_p) * protos[g_i] + lr_p * (target_g[g_i] / w_sum_g[g_i])
                        cn = float(np.linalg.norm(cand))
                        if cn > 1e-8:
                            protos[g_i] = cand / cn

            # 10-Dim Continuous Company-Type `C_{i,t-1}` (strictly `<= t-1`, 0.00% asymmetry!)
            ct_t = np.zeros((n_assets, len(COMPANY_TYPE_10_NAMES)), dtype=np.float64)
            # Protected Ref-500 liquidity mask strictly from `<= t-1` `hist_elig` (B01 invariant!)
            ok_adv_lag = hist_elig & np.isfinite(lag_adv_21) & (lag_adv_21 >= 0.0)
            adv_pos_mask = ok_adv_lag & (lag_adv_21 > 0.0)
            adv_key_lag = np.where(adv_pos_mask, lag_adv_21, -np.inf)
            top_k = int(scr.protected_top_k_ref)
            n_adv_pos = int(np.sum(adv_pos_mask))
            if n_adv_pos > top_k:
                kth_i = n_assets - top_k
                kth_v = float(np.partition(adv_key_lag, kth_i)[kth_i])
                ref500_mask = adv_pos_mask & (adv_key_lag >= kth_v)
            else:
                ref500_mask = hist_elig.copy()

            log_adv_lag = np.where(ok_adv_lag, np.log1p(np.maximum(lag_adv_21, 0.0)), np.nan)
            # Smooth unbounded `asinh(z_raw)` Protected Ref-500 robust score (`P1-02`):
            # preserves exact Top-500 coordinate invariance across `N=500 -> 15,000` while
            # eliminating BOTH the `-3.0235` Blom wall AND the `-4.5` FP32 tanh tail wall!
            ref_adv_ok = ok_adv_lag & ref500_mask
            c3_ref500 = np.zeros((n_assets,), dtype=np.float64)
            if int(np.sum(ref_adv_ok)) >= 3:
                ref_vals = log_adv_lag[ref_adv_ok]
                med_ref = float(np.median(ref_vals))
                q25, q75 = np.percentile(ref_vals, [25.0, 75.0])
                iqr_sc = float(q75 - q25) / 1.3489795003921634
                std_sc = float(np.std(ref_vals))
                scale_ref = max(iqr_sc, std_sc, 0.25)
                z_raw = np.where(
                    ok_adv_lag, (np.where(ok_adv_lag, log_adv_lag, 0.0) - med_ref) / scale_ref, 0.0
                )
                c3_ref500 = np.where(ok_adv_lag, np.arcsinh(z_raw), 0.0)
            elif int(np.sum(ok_adv_lag)) >= 3:
                c3_ref500 = blom_rank_gauss_full_n_tie_safe_1d(
                    log_adv_lag, hist_elig, alpha=cfg.blom_alpha
                )

            tot_ov_var = np.where(
                np.isfinite(lag_ct_gap_var63) & np.isfinite(lag_ct_oc_var63),
                lag_ct_gap_var63 + lag_ct_oc_var63,
                0.0,
            )
            ok_ov_var = (
                hist_elig
                & np.isfinite(lag_ct_gap_var63)
                & np.isfinite(lag_ct_oc_var63)
                & (tot_ov_var > 1e-12)
            )
            ov_share = np.where(
                ok_ov_var,
                np.where(ok_ov_var, lag_ct_gap_var63, 0.0) / np.where(ok_ov_var, tot_ov_var, 1.0),
                0.30,
            )

            ok_dd_lag = hist_elig & prev_valid & np.isfinite(lag_hi_252) & (lag_hi_252 > eps)
            dd_raw_lag = np.where(
                ok_dd_lag,
                np.log(
                    np.maximum(np.where(ok_dd_lag, prev_cl, 1.0), eps)
                    / np.maximum(np.where(ok_dd_lag, lag_hi_252, 1.0), eps)
                ),
                np.nan,
            )
            dd_raw_lag = np.where(ok_dd_lag & (np.abs(dd_raw_lag) <= 3e-9), 0.0, dd_raw_lag)
            c7_dd_blom = blom_rank_gauss_full_n_tie_safe_1d(
                dd_raw_lag, hist_elig, alpha=cfg.blom_alpha
            )

            ct_t[:, 0] = np.where(valid, factor_r2_63, 0.0)
            ct_t[:, 1] = np.where(valid, np.clip(ov_share, 0.0, 1.0), 0.0)
            ct_t[:, 2] = np.where(valid, np.arcsinh(b_macro_t[:, 0]), 0.0)
            ct_t[:, 3] = np.where(valid, c3_ref500, 0.0)
            ct_t[:, 4] = np.where(valid, np.arcsinh(idio_vol_63 / 0.015), 0.0)
            ct_t[:, 5] = np.where(valid, np.tanh(b_macro_t[:, 1] / 1.5), 0.0)
            ct_t[:, 6] = np.where(valid, np.tanh(b_macro_t[:, 3] / 1.5), 0.0)
            ct_t[:, 7] = np.where(valid, c7_dd_blom, 0.0)
            ct_t[:, 8] = np.where(
                valid & np.isfinite(lag_ct_jump63),
                np.clip(np.where(np.isfinite(lag_ct_jump63), lag_ct_jump63, 0.5), 0.0, 1.0),
                0.5,
            )
            ct_t[:, 8] = np.where(valid, ct_t[:, 8], 0.0)
            ct_t[:, 9] = np.where(
                valid,
                np.tanh(np.log1p(age_sessions.astype(np.float64)) / math.log(253.0)),
                0.0,
            )

            # Native `F1..F5` hooks (`exposures_12`, `exposures_6`, `rmt_loadings_5`, `sector_key`)
            # Strictly masked by `emit = valid` so inactive rows are exact `0.0`!
            exp12_t = np.concatenate([b_macro_t, ct_t[:, [0, 1, 3, 4]]], axis=1)  # [N, 12]
            exp6_t = np.where(valid[:, None], exp12_t @ w_exp6_jl, 0.0)
            rmt5_t = u_rmt_t[:, :5] if k_rmt >= 5 else np.pad(u_rmt_t, ((0, 0), (0, 5 - k_rmt)))
            sec_key_t = _normalize_so2_pairs_fp64(concept_blom @ w_sec_jl, valid)

            out_b_macro[t] = np.where(valid[:, None], b_macro_t, 0.0).astype(np.float32)
            out_u_rmt[t] = np.where(valid[:, None], u_rmt_t, 0.0).astype(np.float32)
            out_soft_p[t] = p_cluster_t.astype(np.float32)
            out_ct[t] = ct_t.astype(np.float32)
            out_exp12[t] = np.where(valid[:, None], exp12_t, 0.0).astype(np.float32)
            out_exp6[t] = exp6_t.astype(np.float32)
            out_rmt5[t] = np.where(valid[:, None], rmt5_t, 0.0).astype(np.float32)
            out_sec_key[t] = sec_key_t.astype(np.float32)

            # ---------------------------------------------------------------
            # B) Session-`t` Causal Pure-OHLCV Quantities (`<= t`)
            # ---------------------------------------------------------------
            r_ok = valid & prev_valid & np.isfinite(prev_cl) & (prev_cl > eps)
            p_cl_s = np.where(r_ok, prev_cl, 1.0)
            r1 = np.where(r_ok, np.clip(np.log(c_s / p_cl_s), -0.5, 0.5), np.nan)
            r1_z = np.where(r_ok, r1, 0.0)
            r_gap = np.where(r_ok, np.clip(np.log(o_s / p_cl_s), -0.5, 0.5), np.nan)
            r_gap_z = np.where(r_ok, r_gap, 0.0)
            # Sub-3e-9 relative span (<0.00003 bps, 5x below BRK-A tick) loses >8.5 digits
            # of FP64 mantissa in `(h - l)` under `x3`/`x7`/`/3` rebases; treat as flat (`0.0`).
            # Above 3e-9, `tol_geom=5e-6` on bounded `[-1, 1]` ratios absorbs `eps / span_rel`
            # scaling noise across mixed narrow widths (`1e-8`, `1e-5`, etc.) without chaining.
            min_rel_span = 3e-9
            tol_geom = 5e-6
            bar_span_rel = np.where(valid, np.maximum((h_s - l_s) / h_s, 0.0), 0.0)
            has_span = valid & (bar_span_rel > min_rel_span)
            den_px = np.where(has_span, bar_span_rel, 1.0)
            clv_raw = np.where(
                has_span,
                np.clip((2.0 * ((c_s - l_s) / h_s) - bar_span_rel) / den_px, -1.0, 1.0),
                0.0,
            )
            clv_1d = _rank_input(clv_raw, valid, tol=tol_geom)
            r_oc = np.where(
                valid, np.where(has_span, np.clip(np.log(c_s / o_s), -0.5, 0.5), 0.0), np.nan
            )
            r_oc_z = np.where(valid, r_oc, 0.0)
            h_hl = np.where(has_span, np.log(np.maximum(h_s / l_s, 1.0)), 0.0)
            h_co = np.where(has_span, np.log(c_s / o_s), 0.0)
            h_ho = np.where(has_span, np.log(np.maximum(h_s / o_s, 1.0)), 0.0)
            h_hc = np.where(has_span, np.log(np.maximum(h_s / c_s, 1.0)), 0.0)
            h_lo = np.where(has_span, np.log(np.maximum(l_s / o_s, 1e-6)), 0.0)
            h_lc = np.where(has_span, np.log(np.maximum(l_s / c_s, 1e-6)), 0.0)
            gk_day = np.maximum(0.5 * h_hl * h_hl - gk_c * h_co * h_co, 0.0)
            pk_day = (h_hl * h_hl) / pk_denom
            rs_day = np.maximum(h_ho * h_hc + h_lo * h_lc, 0.0)

            # Build session-`t` 8-factor macro shock vector (exogenous if given, else causal OHLCV)
            endog_masks: tuple[np.ndarray, ...] | None = None
            if ext_macro is not None:
                f_t = np.where(np.isfinite(ext_macro[t]), ext_macro[t], 0.0)
            else:
                # 100%-symmetric endogenous causal factor shocks strictly on session `t`
                w_sqrt_adv = np.where(
                    r_ok,
                    np.sqrt(
                        np.maximum(
                            np.where(
                                np.isfinite(lag_adv_21) & (lag_adv_21 > 0.0), lag_adv_21, dv_pos
                            ),
                            1.0,
                        )
                    ),
                    0.0,
                )
                w_sum = float(np.sum(w_sqrt_adv))
                f0 = float(np.sum(w_sqrt_adv * r1_z) / w_sum) if w_sum > 1e-12 else 0.0
                # f1: low-vol minus high-vol return spread (tie-safe vs 1e-16 FP64 rebase noise)
                if np.any(r_ok):
                    yz_tie = _rank_input(lag_yz_21, r_ok)
                    med_yz = float(np.median(yz_tie[r_ok]))
                    low_v = r_ok & (yz_tie <= med_yz)
                else:
                    low_v = np.zeros((n_assets,), dtype=bool)
                hi_v = r_ok & (~low_v)
                f1 = (float(np.mean(r1_z[low_v])) if np.any(low_v) else 0.0) - (
                    float(np.mean(r1_z[hi_v])) if np.any(hi_v) else 0.0
                )
                # f2: intraday minus gap market spread
                f2 = float(np.mean(r_oc_z[r_ok] - r_gap_z[r_ok])) if np.any(r_ok) else 0.0
                # f3: negative dispersion shock
                f3 = -float(np.std(r1_z[r_ok])) if int(np.sum(r_ok)) >= 2 else 0.0
                # f4: overnight gap market return
                f4 = float(np.mean(r_gap_z[r_ok])) if np.any(r_ok) else 0.0
                # f5: cross-sectional return skew/tail shock
                f5 = (
                    float(np.mean(np.sign(r1_z[r_ok]) * (r1_z[r_ok] ** 2))) if np.any(r_ok) else 0.0
                )
                # f6: causal small-minus-large (SMB proxy) using lag_adv_21
                big_m = r_ok & ref500_mask
                sml_m = r_ok & (~ref500_mask)
                if np.any(big_m) and np.any(sml_m):
                    f6 = float(np.mean(r1_z[sml_m]) - np.mean(r1_z[big_m]))
                    f6_sml_m, f6_big_m = sml_m, big_m
                else:
                    if np.any(r_ok):
                        c3_tie = _rank_input(c3_ref500, r_ok)
                        med_a = float(np.median(c3_tie[r_ok]))
                        f6_sml_m = r_ok & (c3_tie <= med_a)
                        f6_big_m = r_ok & (c3_tie > med_a)
                    else:
                        f6_sml_m = np.zeros((n_assets,), dtype=bool)
                        f6_big_m = np.zeros((n_assets,), dtype=bool)
                    f6 = (float(np.mean(r1_z[f6_sml_m])) if np.any(f6_sml_m) else 0.0) - (
                        float(np.mean(r1_z[f6_big_m])) if np.any(f6_big_m) else 0.0
                    )
                # f7: causal drawdown value-minus-growth (HML proxy) using lagged c7
                val_m = r_ok & (c7_dd_blom <= 0.0)
                gro_m = r_ok & (c7_dd_blom > 0.0)
                f7 = (float(np.mean(r1_z[val_m])) if np.any(val_m) else 0.0) - (
                    float(np.mean(r1_z[gro_m])) if np.any(gro_m) else 0.0
                )
                f_t = np.array([f0, f1, f2, f3, f4, f5, f6, f7], dtype=np.float64)
                endog_masks = (w_sqrt_adv, low_v, hi_v, f6_sml_m, f6_big_m, val_m, gro_m)

            # Macro-residualized return `r_resid_1d` using STRICTLY lagged `B_macro_{t-1}`!
            n_rms_use = min(hist_f_rms_cnt, 252)
            f_rms_lag: np.ndarray | None = None
            sigma_f0_lag = 1.0
            if n_rms_use > 0:
                f_rms_lag = np.sqrt(np.mean(hist_f_rms[:n_rms_use] ** 2, axis=0) + 1e-12)
                sigma_f0_lag = max(float(f_rms_lag[0]), 1e-4)
                f_t_std = np.clip(f_t / np.maximum(f_rms_lag, 1e-6), -6.0, 6.0)
                sys_ret_t = sigma_f0_lag * (b_macro_t @ f_t_std)
            else:
                sys_ret_t = np.full((n_assets,), float(f_t[0]), dtype=np.float64)
            r_resid_1d = np.where(r_ok, np.clip(r1_z - sys_ret_t, -0.5, 0.5), np.nan)
            r_resid_z = np.where(r_ok, r_resid_1d, 0.0)

            # Capture exact `< t` residual prefix sums before pushing `t` (for 0-bit endogenous LOO)
            s_res5_prev: np.ndarray | None = None
            s_res21_prev: np.ndarray | None = None
            if ext_macro is None and cfg.enable_relational_a16_a17:
                s_res5_prev = (
                    np.sum(ring_resid_5.buf_val, axis=0, dtype=np.float64)
                    - ring_resid_5.buf_val[ring_resid_5.ptr]
                )
                s_res21_prev = (
                    np.sum(ring_resid_21.buf_val, axis=0, dtype=np.float64)
                    - ring_resid_21.buf_val[ring_resid_21.ptr]
                )

            # Update rolling rings (strictly causal `<= t`)
            s_roc5, c_roc5 = ring_r_oc_5.push(r_oc_z, valid)
            s_roc21, c_roc21 = ring_r_oc_21.push(r_oc_z, valid)
            s_roc2_21, _ = ring_r_oc2_21.push(r_oc_z * r_oc_z, valid)
            s_rgap21, c_rgap21 = ring_r_gap_21.push(r_gap_z, r_ok)
            s_rgap2_21, _ = ring_r_gap2_21.push(r_gap_z * r_gap_z, r_ok)

            s_roc63, c_roc63 = ring_r_oc_63.push(r_oc_z, valid)
            s_roc2_63, _ = ring_r_oc2_63.push(r_oc_z * r_oc_z, valid)
            s_rgap63, c_rgap63 = ring_r_gap_63.push(r_gap_z, r_ok)
            s_rgap2_63, _ = ring_r_gap2_63.push(r_gap_z * r_gap_z, r_ok)

            s_cmf_n, c_cmf = ring_cmf_num_5.push(clv_1d * dv_pos, dv_ok)
            s_cmf_d, _ = ring_cmf_den_5.push(dv_pos, dv_ok)
            s_pk5, c_pk5 = ring_pk_5.push(pk_day, valid)
            s_r1_5, c_r1_5 = ring_r1_5.push(r1_z, r_ok)
            s_r1_sq5, _ = ring_r1_sq_5.push(r1_z * r1_z, r_ok)
            s_r1_21, c_r1_21 = ring_r1_21.push(r1_z, r_ok)
            s_r1_sq21, _ = ring_r1_sq_21.push(r1_z * r1_z, r_ok)
            s_r1_up21, _ = ring_r1_up2_21.push(r1_z * r1_z, r_ok & (r1_z > 0.0))
            s_r1_dn21, _ = ring_r1_dn2_21.push(r1_z * r1_z, r_ok & (r1_z < 0.0))
            s_gk21, c_gk21 = ring_gk_21.push(gk_day, valid)
            s_rs21, c_rs21 = ring_rs_21.push(rs_day, valid)
            s_abs10, c_abs10 = ring_r1_abs_10.push(np.abs(r1_z), r_ok)
            s_r5_21, c_r5_21 = ring_r5_21.push(s_r1_5, r_ok & (c_r1_5 >= 5))
            s_r5_sq21, _ = ring_r5_sq_21.push(s_r1_5 * s_r1_5, r_ok & (c_r1_5 >= 5))
            s_r1_sq63, c_r1_63 = ring_r1_sq_63.push(r1_z * r1_z, r_ok)
            bp_ok = r_ok & prev_r1_ok
            bp_val = np.where(bp_ok, np.abs(r1_z) * np.abs(np.where(bp_ok, prev_r1, 0.0)), 0.0)
            s_bp62, c_bp62 = ring_bipow_62.push(bp_val, bp_ok)

            s_res5, c_res5 = ring_resid_5.push(r_resid_z, r_ok)
            s_res21, c_res21 = ring_resid_21.push(r_resid_z, r_ok)

            # Volatility estimators (`<= t`)
            gk_vol_21 = np.where(
                valid & (c_gk21 >= 3),
                np.sqrt(np.maximum(s_gk21 / np.maximum(c_gk21, 1).astype(np.float64), 0.0)),
                np.nan,
            )
            c_g21 = np.maximum(c_rgap21, 1).astype(np.float64)
            mu_g21 = s_rgap21 / c_g21
            var_g21 = np.maximum(
                (s_rgap2_21 - c_g21 * mu_g21 * mu_g21) / np.maximum(c_rgap21 - 1, 1), 0.0
            )
            c_o21 = np.maximum(c_roc21, 1).astype(np.float64)
            mu_o21 = s_roc21 / c_o21
            var_o21 = np.maximum(
                (s_roc2_21 - c_o21 * mu_o21 * mu_o21) / np.maximum(c_roc21 - 1, 1), 0.0
            )
            var_rs21 = s_rs21 / np.maximum(c_rs21, 1).astype(np.float64)
            yz_vol_21 = np.where(
                valid & (c_rgap21 >= 5) & (c_roc21 >= 5),
                np.sqrt(np.maximum(var_g21 + yz_k * var_o21 + (1.0 - yz_k) * var_rs21, 0.0)),
                gk_vol_21,
            )
            yz_21_safe = np.maximum(np.where(np.isfinite(yz_vol_21), yz_vol_21, 0.02), 1e-3)

            # Amihud 21d log + exact causal size-residualization (decoupled from `Sym-ChA-v2`!)
            ami_ok = r_ok & dv_ok
            ami_day = np.where(ami_ok, np.abs(r1_z) / np.maximum(dv_pos / 1e6, 1e-3), 0.0)
            s_ami21, c_ami21 = ring_ami_21.push(ami_day, ami_ok)
            amihud_21_log = np.where(
                valid & (c_ami21 >= 5),
                np.log1p(s_ami21 / np.maximum(c_ami21, 1).astype(np.float64)),
                np.nan,
            )
            ami_resid_for_a = (
                residualize_amihud_by_size_fp64(amihud_21_log, lag_adv_21, valid)
                if (cfg.enable_size_resid_amihud or cfg.enable_sym_cha_v2)
                else amihud_21_log
            )
            ami_export_t = ami_resid_for_a if cfg.enable_size_resid_amihud else amihud_21_log
            out_ami_resid[t] = np.where(
                valid & np.isfinite(ami_export_t), ami_export_t, 0.0
            ).astype(np.float32)

            # ---------------------------------------------------------------
            # C) `Sym-ChA-v2` (+14 Pure-OHLCV High-SNR Signals, `<= t`)
            # ---------------------------------------------------------------
            close_pos_t = np.where(valid, c_s, np.nan)
            hist_close_ffd[seg_loc % ffd_w] = close_pos_t
            hist_close_11[seg_loc % 11] = close_pos_t
            hist_r1_32[seg_loc % fft_w] = r1_z
            hist_r1_ok_32[seg_loc % fft_w] = r_ok

            if cfg.enable_sym_cha_v2:
                # 0. `sym_oc_minus_mkt_oc_vol`
                core_oc_ok = valid & ref500_mask
                mkt_oc = (
                    float(np.mean(r_oc_z[core_oc_ok]))
                    if np.any(core_oc_ok)
                    else (float(np.mean(r_oc_z[valid])) if np.any(valid) else 0.0)
                )
                f_oc_mkt_vol = np.where(valid, (r_oc_z - mkt_oc) / yz_21_safe, np.nan)

                # 1. `sym_r_id_5d`
                f_r_id_5d = np.where(valid & (c_roc5 >= 3), s_roc5, np.nan)

                # 2. `sym_cmf_5d` (exact 5-row sum -> ZERO floating-point subtraction ghosts!)
                s_cmf_n_exact = np.sum(ring_cmf_num_5.buf_val, axis=0, dtype=np.float64)
                s_cmf_d_exact = np.sum(ring_cmf_den_5.buf_val, axis=0, dtype=np.float64)
                ok_cmf = valid & (c_cmf >= 3) & (s_cmf_d_exact > 1e-12)
                f_cmf_5d = np.where(
                    ok_cmf,
                    np.clip(s_cmf_n_exact / np.where(ok_cmf, s_cmf_d_exact, 1.0), -1.0, 1.0),
                    np.nan,
                )

                # 3. `sym_pk_vs_rv_5d`
                pk_vol_5 = np.sqrt(np.maximum(s_pk5 / np.maximum(c_pk5, 1).astype(np.float64), 0.0))
                n5 = np.maximum(c_r1_5, 1).astype(np.float64)
                mu5 = s_r1_5 / n5
                c2c_vol_5 = np.sqrt(
                    np.maximum((s_r1_sq5 - n5 * mu5 * mu5) / np.maximum(c_r1_5 - 1, 1), 0.0)
                )
                f_pk_vs_rv_5d = np.where(
                    valid & (c_pk5 >= 3) & (c_r1_5 >= 3),
                    np.log(np.maximum(pk_vol_5, 1e-4) / np.maximum(c2c_vol_5, 1e-4)),
                    np.nan,
                )

                # 4. `sym_gk_vs_c2c_21d` (computed inside Ch A -> zero B->A link!)
                n21 = np.maximum(c_r1_21, 1).astype(np.float64)
                mu21 = s_r1_21 / n21
                c2c_vol_21 = np.sqrt(
                    np.maximum((s_r1_sq21 - n21 * mu21 * mu21) / np.maximum(c_r1_21 - 1, 1), 0.0)
                )
                f_gk_vs_c2c_21d = np.where(
                    valid & (c_gk21 >= 5) & (c_r1_21 >= 5) & np.isfinite(gk_vol_21),
                    np.log(
                        np.maximum(np.where(np.isfinite(gk_vol_21), gk_vol_21, 1e-4), 1e-4)
                        / np.maximum(c2c_vol_21, 1e-4)
                    ),
                    np.nan,
                )

                # 5. `sym_signed_semivar_21d` (Bollerslev-Li-Zhao 2020, inside Ch A!)
                rv_tot_21 = s_r1_up21 + s_r1_dn21
                f_signed_semivar_21d = np.where(
                    valid & (c_r1_21 >= 5) & (rv_tot_21 > 1e-10),
                    (s_r1_up21 - s_r1_dn21) / np.maximum(rv_tot_21, 1e-10),
                    np.nan,
                )

                # 6. `sym_vol_surp_x_r1_5d`
                ok_dvs = dv_ok & np.isfinite(lag_adv_21)
                dv_surp = np.where(
                    ok_dvs,
                    np.log(
                        (dv_pos + 1.0) / (np.maximum(np.where(ok_dvs, lag_adv_21, 0.0), 0.0) + 1.0)
                    ),
                    np.nan,
                )
                idio_5d_raw = np.where(valid & (c_res5 >= 3), s_res5, np.nan)
                b_idio5 = blom_rank_gauss_full_n_tie_safe_1d(
                    idio_5d_raw, valid, alpha=cfg.blom_alpha
                )
                b_dvs = blom_rank_gauss_full_n_tie_safe_1d(dv_surp, valid, alpha=cfg.blom_alpha)
                f_vol_surp_x_r5 = np.where(
                    valid & np.isfinite(idio_5d_raw) & np.isfinite(dv_surp), b_idio5 * b_dvs, np.nan
                )

                # 7. `sym_idio_rev5_x_amihud21` (always uses size-residualized Amihud -> 0-byte
                #    isolation from `enable_size_resid_amihud` export toggle!)
                b_ami = blom_rank_gauss_full_n_tie_safe_1d(
                    ami_resid_for_a, valid, alpha=cfg.blom_alpha
                )
                f_rev5_x_ami = np.where(
                    valid & np.isfinite(idio_5d_raw) & np.isfinite(ami_resid_for_a),
                    -b_idio5 * b_ami,
                    np.nan,
                )

                # 12. `sym_np_kaufman_eff_10d` (requires full 10/10 valid consecutive returns +
                #     exact ratio `log(C_t / C_{t-10})`!)
                f_kaufman_10d = np.full((n_assets,), np.nan, dtype=np.float64)
                if seg_loc >= 10:
                    c_10 = hist_close_11[(seg_loc - 10) % 11]
                    ok_k10 = valid & np.isfinite(c_10) & (c_10 > eps) & (c_abs10 >= 10)
                    net_move = np.abs(
                        np.log(np.where(ok_k10, c_s, 1.0) / np.where(ok_k10, c_10, 1.0))
                    )
                    f_kaufman_10d = np.where(
                        ok_k10, np.clip(net_move / (s_abs10 + 1e-8), 0.0, 1.0), np.nan
                    )

                # 8. `sym_clv1_x_noise_er10`
                b_clv1 = blom_rank_gauss_full_n_tie_safe_1d(clv_1d, valid, alpha=cfg.blom_alpha)
                er_use = np.where(np.isfinite(f_kaufman_10d), f_kaufman_10d, 0.316227766)
                f_clv_x_er10 = np.where(valid, -b_clv1 * (1.0 - er_use), np.nan)

                # 9. `sym_ffd_centered_035_64` (exact ratio `log(C_{t-k} / C_{t-63})` -> 0-ULP
                #    under power-of-2 rebases!)
                f_ffd = np.full((n_assets,), np.nan, dtype=np.float64)
                if ffd_weights is not None and seg_loc >= ffd_w - 1:
                    # Chronological lags k=0..ffd_w-1 (`k=0` is `t`, `k=ffd_w-1` is `t-(ffd_w-1)`)
                    lag_slots = (seg_loc - np.arange(ffd_w, dtype=np.int64)) % ffd_w
                    c_win = hist_close_ffd[lag_slots]  # [64, N]
                    anchor_c = c_win[-1]  # C_{t-63}
                    ok_ffd = valid & np.all(np.isfinite(c_win) & (c_win > eps), axis=0)
                    c_safe = np.where(ok_ffd[None, :], c_win, 1.0)
                    anc_safe = np.where(ok_ffd, anchor_c, 1.0)
                    centered = np.log(c_safe / anc_safe[None, :])
                    f_ffd = np.where(ok_ffd, ffd_weights @ centered, np.nan)

                # 10. `sym_on_id_spread_21d` (W3C-SIG-AUD-5: count-normalized daily mean spread!)
                f_on_id_21d = np.where(
                    valid & (c_rgap21 >= 5) & (c_roc21 >= 5),
                    (s_rgap21 / np.maximum(c_rgap21, 1).astype(np.float64))
                    - (s_roc21 / np.maximum(c_roc21, 1).astype(np.float64)),
                    np.nan,
                )

                # 11. `sym_np_vr_log_5d` (Lo-MacKinlay variance ratio over 21d)
                n_vr5 = np.maximum(c_r5_21, 1).astype(np.float64)
                mu_vr5 = s_r5_21 / n_vr5
                var_r5 = np.maximum(
                    (s_r5_sq21 - n_vr5 * mu_vr5 * mu_vr5) / np.maximum(c_r5_21 - 1, 1), 0.0
                )
                var_r1 = c2c_vol_21 * c2c_vol_21
                f_vr_log_5d = np.where(
                    valid & (c_r5_21 >= 5) & (c_r1_21 >= 10) & (var_r1 > 1e-10),
                    np.clip(
                        np.log(np.maximum(var_r5, 1e-10) / np.maximum(5.0 * var_r1, 1e-10)),
                        -4.0,
                        4.0,
                    ),
                    np.nan,
                )

                # 13. `sym_np_spec_entropy_32d` (full 32/32 valid returns, DC excluded, `log(16)`!)
                f_spec_ent = np.full((n_assets,), np.nan, dtype=np.float64)
                if seg_loc >= fft_w - 1:
                    fft_slots = (seg_loc - fft_w + 1 + np.arange(fft_w, dtype=np.int64)) % fft_w
                    r32 = hist_r1_32[fft_slots]  # [32, N]
                    ok32 = valid & (np.sum(hist_r1_ok_32[fft_slots], axis=0) == fft_w)
                    if np.any(ok32):
                        rc = r32[:, ok32]
                        rc = rc - np.mean(rc, axis=0, keepdims=True)
                        psd = (np.abs(np.fft.rfft(rc, axis=0)) ** 2)[1:, :]  # [16, N_ok] (no DC!)
                        psd_sum = np.sum(psd, axis=0, keepdims=True)
                        good_p = psd_sum[0] > 1e-14
                        p_prob = np.where(
                            good_p[None, :],
                            psd / np.where(good_p[None, :], psd_sum, 1.0),
                            1.0 / 16.0,
                        )
                        ent = (
                            -np.sum(
                                np.where(
                                    p_prob > 1e-15, p_prob * np.log(np.maximum(p_prob, 1e-15)), 0.0
                                ),
                                axis=0,
                            )
                            / log_16
                        )
                        vals_ent = np.where(good_p, np.clip(ent, 0.0, 1.0), np.nan)
                        f_spec_ent[ok32] = vals_ent

                raw_v2 = (
                    f_oc_mkt_vol,
                    f_r_id_5d,
                    f_cmf_5d,
                    f_pk_vs_rv_5d,
                    f_gk_vs_c2c_21d,
                    f_signed_semivar_21d,
                    f_vol_surp_x_r5,
                    f_rev5_x_ami,
                    f_clv_x_er10,
                    f_ffd,
                    f_on_id_21d,
                    f_vr_log_5d,
                    f_kaufman_10d,
                    f_spec_ent,
                )
                for j, raw_col in enumerate(raw_v2):
                    if cfg.blom_mode_cha_v2 == "protected_ref":
                        out_cha_v2[t, :, j] = blom_rank_gauss_protected_reference_1d(
                            _rank_input(raw_col, valid), valid, ref500_mask, alpha=cfg.blom_alpha
                        ).astype(np.float32)
                    else:
                        out_cha_v2[t, :, j] = blom_rank_gauss_full_n_tie_safe_1d(
                            raw_col, valid, alpha=cfg.blom_alpha
                        ).astype(np.float32)

            # ---------------------------------------------------------------
            # D) Waking Dead `Base51 charts[N, 8]` (8-Dim Causal Candle Geometry)
            # ---------------------------------------------------------------
            body_raw = np.where(
                has_span,
                np.clip(((c_s - o_s) / h_s) / den_px, -1.0, 1.0),
                0.0,
            )
            body_ratio_t = _rank_input(body_raw, valid, tol=tol_geom)
            wick_asym_t = _rank_input(body_ratio_t - clv_1d, valid, tol=tol_geom)
            abs_body = np.abs(body_ratio_t)
            # Smooth continuous soft-bin probabilities (cures discrete 20-bar modal-tie collapse!)
            p_m_day = 1.0 / (1.0 + np.exp(-np.clip((abs_body - 0.70) / 0.08, -20.0, 20.0)))
            p_d_day = 1.0 / (1.0 + np.exp(-np.clip((0.20 - abs_body) / 0.08, -20.0, 20.0)))
            p_b_day = np.maximum(1.0 - p_m_day - p_d_day, 1e-4)
            p_sum_day = p_m_day + p_d_day + p_b_day
            is_maru = np.where(valid, p_m_day / p_sum_day, 0.0)
            is_doji = np.where(valid, p_d_day / p_sum_day, 0.0)
            is_midb = np.where(valid, p_b_day / p_sum_day, 0.0)
            dldv_t = np.where(
                dv_ok & prev_valid & np.isfinite(prev_ldv),
                ldv_t - np.where(np.isfinite(prev_ldv), prev_ldv, 0.0),
                0.0,
            )
            vp_ok_t = r_ok & dv_ok & np.isfinite(prev_ldv)

            g_slot = seg_loc % chart_w
            hist_body_20[g_slot] = np.where(valid, body_ratio_t, 0.0)
            hist_wick_20[g_slot] = np.where(valid, wick_asym_t, 0.0)
            hist_maru_20[g_slot] = is_maru
            hist_doji_20[g_slot] = is_doji
            hist_midb_20[g_slot] = is_midb
            hist_geom_ok_20[g_slot] = valid
            hist_close_20[g_slot] = close_pos_t
            hist_dldv_20[g_slot] = np.where(vp_ok_t, dldv_t, 0.0)
            hist_r1_20[g_slot] = np.where(vp_ok_t, r1_z, 0.0)
            hist_vp_ok_20[g_slot] = vp_ok_t

            if cfg.enable_charts_geom_8:
                c_g20 = np.sum(hist_geom_ok_20, axis=0)
                ok_g20 = valid & (c_g20 >= 5)
                den_g20 = np.maximum(c_g20, 1).astype(np.float64)
                mean_body_20 = np.where(ok_g20, np.sum(hist_body_20, axis=0) / den_g20, np.nan)
                mean_wick_20 = np.where(ok_g20, np.sum(hist_wick_20, axis=0) / den_g20, np.nan)

                p_m = np.sum(hist_maru_20, axis=0, dtype=np.float64) / den_g20
                p_d = np.sum(hist_doji_20, axis=0, dtype=np.float64) / den_g20
                p_b = np.sum(hist_midb_20, axis=0, dtype=np.float64) / den_g20
                ent3 = -(
                    np.where(p_m > 1e-12, p_m * np.log(np.maximum(p_m, 1e-12)), 0.0)
                    + np.where(p_d > 1e-12, p_d * np.log(np.maximum(p_d, 1e-12)), 0.0)
                    + np.where(p_b > 1e-12, p_b * np.log(np.maximum(p_b, 1e-12)), 0.0)
                ) / math.log(3.0)
                maru_doji_ent = np.where(ok_g20, np.clip(ent3, 0.0, 1.0), np.nan)

                # 20d volume-price correlation
                c_vp = np.sum(hist_vp_ok_20, axis=0)
                ok_vp = valid & (c_vp >= 5)
                n_vp = np.maximum(c_vp, 1).astype(np.float64)
                mr = np.sum(hist_r1_20, axis=0) / n_vp
                mv = np.sum(hist_dldv_20, axis=0) / n_vp
                dr = (hist_r1_20 - mr[None, :]) * hist_vp_ok_20
                dv_c = (hist_dldv_20 - mv[None, :]) * hist_vp_ok_20
                cov_vp = np.sum(dr * dv_c, axis=0)
                den_vp = np.sqrt(
                    np.maximum(np.sum(dr * dr, axis=0) * np.sum(dv_c * dv_c, axis=0), 0.0)
                )
                vp_div = np.where(
                    ok_vp & (den_vp > 1e-12),
                    np.clip(cov_vp / np.maximum(den_vp, 1e-12), -1.0, 1.0),
                    np.nan,
                )

                # Orthogonal 20-bar trend slope & curvature on exact ratio `log(C_s / C_{t-19})`
                slope_20 = np.full((n_assets,), np.nan, dtype=np.float64)
                curv_20 = np.full((n_assets,), np.nan, dtype=np.float64)
                if seg_loc >= chart_w - 1:
                    c20_slots = (
                        seg_loc - chart_w + 1 + np.arange(chart_w, dtype=np.int64)
                    ) % chart_w
                    c20 = hist_close_20[c20_slots]  # [20, N]
                    ok_lc20 = valid & np.all(np.isfinite(c20) & (c20 > eps), axis=0)
                    anc20 = np.where(ok_lc20, c20[0], 1.0)
                    c20_safe = np.where(ok_lc20[None, :], c20, 1.0)
                    rel_lc20 = np.log(c20_safe / anc20[None, :])
                    scale20 = yz_21_safe * math.sqrt(float(chart_w))
                    slope_20 = np.where(ok_lc20, (leg1 @ rel_lc20) / scale20, np.nan)
                    curv_20 = np.where(ok_lc20, (leg2 @ rel_lc20) / scale20, np.nan)

                geom_raw = (
                    np.where(valid, body_ratio_t, np.nan),
                    mean_body_20,
                    np.where(valid, wick_asym_t, np.nan),
                    mean_wick_20,
                    maru_doji_ent,
                    vp_div,
                    slope_20,
                    curv_20,
                )
                for j, g_col in enumerate(geom_raw):
                    out_charts[t, :, j] = blom_rank_gauss_full_n_tie_safe_1d(
                        g_col, valid, alpha=cfg.blom_alpha
                    ).astype(np.float32)
                out_charts_mask[t] = valid.astype(np.float32)

            # ---------------------------------------------------------------
            # E) `O(N * K)` Zero-Self-Bleed LOO Relational Signals (`A16/A17/A18`)
            #    + `+2` `0`-XOR Channel-B Contagion Risk Features
            # ---------------------------------------------------------------
            need_disp = bool(cfg.enable_relational_a16_a17 or cfg.enable_chb_contagion_2)
            disp_g_t = np.zeros((g_c,), dtype=np.float64)
            disp_i_t = np.zeros((n_assets,), dtype=np.float64)
            if need_disp:
                # Session-`t` cluster dispersion (soft-cluster weighted RMS of `r_resid_1d`)
                p_ok_r = np.where(r_ok[:, None], p_cluster_t, 0.0)
                w_g_sum = np.maximum(np.sum(p_ok_r, axis=0), 1e-6)  # [G]
                mu_g = (p_ok_r.T @ r_resid_z) / w_g_sum  # [G]
                diff_ng = r_resid_z[:, None] - mu_g[None, :]  # [N, G]
                disp_g_t = np.sqrt(
                    np.maximum(np.sum(p_ok_r * (diff_ng * diff_ng), axis=0) / w_g_sum, 0.0)
                )  # [G]
                disp_ratio_g = disp_g_t / np.maximum(
                    np.where(np.isfinite(lag_cl_disp_63), lag_cl_disp_63, 0.015), 1e-4
                )
                disp_i_t = p_cluster_t @ disp_ratio_g  # [N]

            if cfg.enable_relational_a16_a17:
                # Hou (2007) asymmetric bellwether weight strictly from `<= t-1`:
                # `w_lead = sigmoid(2 * ct_size_liq_ref500_z) * (1 - 0.5 * ct_factor_r2_63d)`
                sig_c3 = 1.0 / (1.0 + np.exp(-np.clip(2.0 * ct_t[:, 3], -20.0, 20.0)))
                w_lead_t = np.where(valid, sig_c3 * (1.0 - 0.5 * ct_t[:, 0]), 0.0)
                w_eq_t = valid.astype(np.float64)

                r_res_5d = np.where(valid & (c_res5 >= 3), s_res5, np.nan)
                r_res_21d = np.where(valid & (c_res21 >= 5), s_res21, np.nan)
                ok_5d_t = valid & np.isfinite(r_res_5d)
                ok_21d_t = valid & np.isfinite(r_res_21d)

                if ext_macro is not None:
                    loo_lead_1d, peer_ok_1d = compute_loo_soft_cluster_spillover_fp64(
                        r_resid_1d, p_cluster_t, w_lead_t, r_ok, return_peer_ok=True
                    )
                    loo_peer_5d, peer_ok_5d_eq = compute_loo_soft_cluster_spillover_fp64(
                        r_res_5d, p_cluster_t, w_eq_t, ok_5d_t, return_peer_ok=True
                    )
                    loo_lead_5d, peer_ok_5d_ld = compute_loo_soft_cluster_spillover_fp64(
                        r_res_5d, p_cluster_t, w_lead_t, ok_5d_t, return_peer_ok=True
                    )
                    loo_lead_21d, peer_ok_21d_ld = compute_loo_soft_cluster_spillover_fp64(
                        r_res_21d, p_cluster_t, w_lead_t, ok_21d_t, return_peer_ok=True
                    )
                    z_res_t = np.where(r_ok, r_resid_z / np.maximum(lag_yz_21, 1e-3), 0.0)
                    vz_loo = _exclusive_sum_axis0_fp64(rect_v_tx * z_res_t[:, None])
                else:
                    # Endogenous factor path: exact 0-bit receiver exclusion across all 8 factors!
                    if endog_masks is None:
                        raise RuntimeError("Internal state error: missing endogenous factor masks")
                    w_sq_a, lv_m, hv_m, f6s_m, f6b_m, vm_m, gm_m = endog_masks
                    f_loo_n8 = _compute_endogenous_loo_factors_fp64(
                        r_ok, r1_z, r_oc_z, r_gap_z, w_sq_a, lv_m, hv_m, f6s_m, f6b_m, vm_m, gm_m
                    )
                    if n_rms_use > 0 and f_rms_lag is not None:
                        f_loo_std = np.clip(
                            f_loo_n8 / np.maximum(f_rms_lag[None, :], 1e-6), -6.0, 6.0
                        )
                        b_eff_n8 = sigma_f0_lag * b_macro_t
                    else:
                        f_loo_std = f_loo_n8
                        b_eff_n8 = np.zeros((n_assets, 8), dtype=np.float64)
                        b_eff_n8[:, 0] = 1.0

                    zeros_n = np.zeros((n_assets,), dtype=np.float64)
                    today_r1 = np.where(r_ok, r1_z, 0.0)
                    today_beff = np.where(r_ok[:, None], b_eff_n8, 0.0)
                    loo_lead_1d, peer_ok_1d = _compute_endogenous_loo_spillover_fp64(
                        zeros_n, today_r1, today_beff, f_loo_std, p_cluster_t, w_lead_t, r_ok
                    )
                    base_5 = s_res5_prev if s_res5_prev is not None else zeros_n
                    base_21 = s_res21_prev if s_res21_prev is not None else zeros_n
                    loo_peer_5d, peer_ok_5d_eq = _compute_endogenous_loo_spillover_fp64(
                        base_5, today_r1, today_beff, f_loo_std, p_cluster_t, w_eq_t, ok_5d_t
                    )
                    loo_lead_5d, peer_ok_5d_ld = _compute_endogenous_loo_spillover_fp64(
                        base_5, today_r1, today_beff, f_loo_std, p_cluster_t, w_lead_t, ok_5d_t
                    )
                    loo_lead_21d, peer_ok_21d_ld = _compute_endogenous_loo_spillover_fp64(
                        base_21, today_r1, today_beff, f_loo_std, p_cluster_t, w_lead_t, ok_21d_t
                    )
                    inv_yz = 1.0 / np.maximum(lag_yz_21, 1e-3)
                    z_r1_t = np.where(r_ok, r1_z * inv_yz, 0.0)
                    vz_loo = _exclusive_sum_axis0_fp64(rect_v_tx * z_r1_t[:, None])
                    for m_idx in range(8):
                        z_bm = np.where(r_ok, b_eff_n8[:, m_idx] * inv_yz, 0.0)
                        if np.any(z_bm != 0.0):
                            vz_loo = (
                                vz_loo
                                - _exclusive_sum_axis0_fp64(rect_v_tx * z_bm[:, None])
                                * f_loo_std[:, m_idx : m_idx + 1]
                            )

                # A16: 5d LOO peer-residual reversal (singletons masked via `peer_ok_5d_eq`!)
                a16_raw = np.where(
                    ok_5d_t & peer_ok_5d_eq,
                    -(np.where(ok_5d_t, r_res_5d, 0.0) - loo_peer_5d),
                    np.nan,
                )
                # A17: 1d bellwether lead-lag (`r_LOO_lead - r_i`)
                a17_raw = np.where(r_ok & peer_ok_1d, loo_lead_1d - r_resid_z, np.nan)
                # 5d & 21d LOO bellwether peer momentum
                pm5_raw = np.where(ok_5d_t & peer_ok_5d_ld, loo_lead_5d, np.nan)
                pm21_raw = np.where(ok_21d_t & peer_ok_21d_ld, loo_lead_21d, np.nan)
                # Dispersion-gated 1d reversal
                disp_rev_raw = np.where(
                    r_ok & peer_ok_1d,
                    -(r_resid_z - loo_lead_1d) / (1.0 + 2.0 * np.clip(disp_i_t, 0.0, 10.0)),
                    np.nan,
                )
                # Asymmetric rectangular lead-lag RMT forecast with exact 0-bit j != i exclusion
                rect_ll_raw = np.where(
                    r_ok & (int(np.sum(r_ok)) >= 2),
                    np.sum((rect_u_rec * rect_s_ll[None, :]) * vz_loo, axis=1),
                    np.nan,
                )

                rel_raw_list: list[np.ndarray] = [
                    a16_raw,
                    a17_raw,
                    pm5_raw,
                    pm21_raw,
                    disp_rev_raw,
                    rect_ll_raw,
                ]

                if cfg.enable_a18_levy_area:
                    # A18: FP64 sliding depth-2 Levy area vs LOO leaders (`peer_ok_1d` gated!)
                    lev_ok = r_ok & peer_ok_1d
                    u_lev = np.where(lev_ok, loo_lead_1d / np.maximum(lag_yz_21, 1e-3), 0.0)
                    v_lev = np.where(lev_ok, r_resid_z / np.maximum(lag_yz_21, 1e-3), 0.0)
                    area_t, cnt_lev = levy_leader.push(u_lev, v_lev, lev_ok)
                    a18_raw = np.where(
                        lev_ok & (cnt_lev >= max(5, int(cfg.levy_window) // 2)),
                        np.clip(area_t / math.sqrt(float(cfg.levy_window)), -25.0, 25.0),
                        np.nan,
                    )
                    rel_raw_list.append(a18_raw)

                for j, r_col in enumerate(rel_raw_list):
                    out_rel_cha[t, :, j] = blom_rank_gauss_full_n_tie_safe_1d(
                        r_col, valid, alpha=cfg.blom_alpha
                    ).astype(np.float32)

            if cfg.enable_chb_contagion_2:
                # Strictly unsigned `0`-XOR Channel-B contagion risk features (`B -/-> A`!)
                chb0 = np.where(valid, np.log1p(np.clip(disp_i_t, 0.0, 20.0)), 0.0)
                chb1 = np.where(valid, ct_t[:, 0] * np.log1p(np.abs(sys_ret_t) / 0.01), 0.0)
                out_rel_chb[t, :, 0] = chb0.astype(np.float32)
                out_rel_chb[t, :, 1] = chb1.astype(np.float32)

            # ---------------------------------------------------------------
            # F) Advance Strictly Causal Lagged States (`t -> t+1`)
            # ---------------------------------------------------------------
            # Push session-`t` clipped returns & factors into `hist_*_macro` AFTER `<= t-1`!
            r_clip_t = np.where(
                r_ok,
                np.clip(
                    r1_z, -5.0 * np.maximum(lag_yz_21, 0.01), 5.0 * np.maximum(lag_yz_21, 0.01)
                ),
                0.0,
            )
            m_slot = seg_loc % w_macro
            hist_r_macro[m_slot] = _rank_input(r_clip_t, r_ok)
            hist_v_macro[m_slot] = r_ok
            hist_f_macro[m_slot] = f_t
            hist_f_rms[hist_f_rms_cnt % 252] = f_t
            hist_f_rms_cnt += 1
            macro_buf_len += 1

            # Update 21d ADV (clearing stale ADV after >21d halt!), 252d high & 63d stats
            s_dv21, c_dv21 = ring_dv_21.push(dv_pos, dv_ok)
            lag_adv_21 = np.where(
                c_dv21 >= 3, s_dv21 / np.maximum(c_dv21, 1).astype(np.float64), np.nan
            )
            lag_yz_21 = np.where(np.isfinite(yz_vol_21) & (yz_vol_21 > 1e-4), yz_vol_21, lag_yz_21)
            lag_hi_252 = ext_hi_252.push_and_query(h_s, valid)

            # 63d overnight vs intraday variance + bipower jump share for next session `C_{t}`
            cg63 = np.maximum(c_rgap63, 1).astype(np.float64)
            mg63 = s_rgap63 / cg63
            lag_ct_gap_var63 = np.where(
                c_rgap63 >= 10,
                np.maximum((s_rgap2_63 - cg63 * mg63 * mg63) / np.maximum(c_rgap63 - 1, 1), 0.0),
                np.nan,
            )
            co63 = np.maximum(c_roc63, 1).astype(np.float64)
            mo63 = s_roc63 / co63
            lag_ct_oc_var63 = np.where(
                c_roc63 >= 10,
                np.maximum((s_roc2_63 - co63 * mo63 * mo63) / np.maximum(c_roc63 - 1, 1), 0.0),
                np.nan,
            )
            # Smooth continuous count-normalized BNS jump share in (0, 1) (`W3C-SIG-AUD-2` fix):
            # normalizes RV by `c_r1_63` & BV by `c_bp62` (0 IPO / intermittent count bias!)
            ok_j63 = (c_r1_63 >= 10) & (c_bp62 >= 9) & (s_r1_sq63 > 1e-10) & (s_bp62 > 1e-10)
            rv_mean_63 = s_r1_sq63 / np.maximum(c_r1_63, 1).astype(np.float64)
            bv_mean_62 = (bns_pi2 * s_bp62) / np.maximum(c_bp62, 1).astype(np.float64)
            log_rv_bv_63 = np.where(
                ok_j63,
                np.log(np.maximum(rv_mean_63, 1e-12) / np.maximum(bv_mean_62, 1e-12)),
                0.0,
            )
            lag_ct_jump63 = np.where(ok_j63, 0.5 + 0.5 * np.tanh(log_rv_bv_63), np.nan)

            if need_disp:
                s_cd63, c_cd63 = ring_cl_disp_63.push(disp_g_t, disp_g_t > 0.0)
                lag_cl_disp_63 = np.where(
                    c_cd63 >= 5, s_cd63 / np.maximum(c_cd63, 1).astype(np.float64), lag_cl_disp_63
                )

            if np.any(u_elig_t):
                lag_u_rmt = u_rmt_t
                lag_u_rmt_elig = u_elig_t

            age_sessions = np.where(valid, age_sessions + 1, age_sessions)
            last_valid_loc = np.where(valid, seg_loc, last_valid_loc)
            prev_valid = valid
            prev_cl = np.where(valid, c_s, np.nan)
            prev_ldv = np.where(dv_ok, ldv_t, np.nan)
            prev_r1 = r1
            prev_r1_ok = r_ok
            seg_loc += 1

        # Restore caller's asset-axis order when canonical `asset_ids` alignment was applied
        if inv_order is not None:
            out_b_macro = out_b_macro[:, inv_order, :]
            out_u_rmt = out_u_rmt[:, inv_order, :]
            out_soft_p = out_soft_p[:, inv_order, :]
            out_ct = out_ct[:, inv_order, :]
            out_exp6 = out_exp6[:, inv_order, :]
            out_exp12 = out_exp12[:, inv_order, :]
            out_rmt5 = out_rmt5[:, inv_order, :]
            out_sec_key = out_sec_key[:, inv_order, :]
            out_cha_v2 = out_cha_v2[:, inv_order, :]
            out_charts = out_charts[:, inv_order, :]
            out_charts_mask = out_charts_mask[:, inv_order]
            out_ami_resid = out_ami_resid[:, inv_order]
            out_rel_cha = out_rel_cha[:, inv_order, :]
            out_rel_chb = out_rel_chb[:, inv_order, :]

        return Wave3CSignalBundleResult(
            enabled=True,
            n_sessions=t_len,
            n_assets=n_assets,
            b_macro=out_b_macro,
            u_rmt=out_u_rmt,
            soft_clusters=out_soft_p,
            company_type=out_ct,
            exposures_6=out_exp6,
            exposures_12=out_exp12,
            rmt_loadings_5=out_rmt5,
            sector_key=out_sec_key,
            sym_cha_v2_extra=out_cha_v2,
            charts_geom_8=out_charts,
            charts_mod_mask=out_charts_mask,
            amihud_21d_size_resid=out_ami_resid,
            rel_cha=out_rel_cha,
            rel_chb=out_rel_chb,
            is_segment_start=is_seg_start,
            prototypes_final=protos,
            company_type_names=COMPANY_TYPE_10_NAMES,
            sym_cha_v2_extra_names=SYM_CHA_V2_EXTRA_NAMES if cfg.enable_sym_cha_v2 else (),
            charts_geom_8_names=CHARTS_GEOM_8_NAMES if cfg.enable_charts_geom_8 else (),
            rel_cha_names=rel_names if cfg.enable_relational_a16_a17 else (),
            rel_chb_names=REL_CHB_CONTAGION_NAMES if cfg.enable_chb_contagion_2 else (),
        )


def extract_wave3c_symmetric_sector_and_signals(
    *,
    open_adj: np.ndarray,
    high_adj: np.ndarray,
    low_adj: np.ndarray,
    close_adj: np.ndarray,
    dollar_vol_raw: np.ndarray,
    active_mask: np.ndarray,
    session_days: Sequence[int] | np.ndarray,
    macro_factors_t8: np.ndarray | None = None,
    frozen_prototypes: np.ndarray | None = None,
    source_names_audit: Sequence[str] | None = None,
    exchange_values_audit: Sequence[str] | None = None,
    asset_ids: Sequence[int] | np.ndarray | None = None,
    config: Wave3CSignalBundleConfig | None = None,
) -> Wave3CSignalBundleResult:
    """Functional convenience entry point for `Wave3CSymmetricSectorAndSignalsExtractor`."""
    return Wave3CSymmetricSectorAndSignalsExtractor(config).extract_panel(
        open_adj=open_adj,
        high_adj=high_adj,
        low_adj=low_adj,
        close_adj=close_adj,
        dollar_vol_raw=dollar_vol_raw,
        active_mask=active_mask,
        session_days=session_days,
        macro_factors_t8=macro_factors_t8,
        frozen_prototypes=frozen_prototypes,
        source_names_audit=source_names_audit,
        exchange_values_audit=exchange_values_audit,
        asset_ids=asset_ids,
    )

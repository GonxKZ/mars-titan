"""Full-dataset coverage, zero-duplication, Pass 1A closure, and Mode A/B isolation tests.

Verifies the real materialized overlays and audit manifests in
``<STATE_ROOT>/v15_clean_data_layer/full_dataset_overlays/``
and ``reports/v15_full_dataset_1926_2026_audit.md`` without mocks or synthetic shortcuts.
"""

from __future__ import annotations

import copy
import datetime as dt
import hashlib
import json
import math
import shutil
import sys
import tempfile
from collections.abc import Mapping
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from mars_titan.v15.contracts.asset_uid import (
    ASSET_UID_MASK_62,
    GOLDEN_UID_A,
    GOLDEN_UID_COMBOUSDT_PERP,
    GOLDEN_UID_KF_PORT_1540,
    UNKNOWN_LISTING_DATE_TOKEN,
    AssetRegistryV15,
    build_canonical_asset_descriptor,
    build_crypto_asset_descriptor,
    compute_asset_uid,
    discover_binance_um_perp_only_symbols,
    extract_canonical_crypto_listing_dates_from_store,
)
from mars_titan.v15.contracts.horizon_labels import (
    build_shifted_h1y_pre2024_calendar,
    session_close_ts_ns,
    session_open_ts_ns,
)
from mars_titan.v15.contracts.paths import resolve_sublayer_root
from mars_titan.v15.contracts.types import (
    PADDING_ASSET_UID,
    PRE_2024_EPOCH_DAY,
    SEAL_CUTOFF_TS_NS,
    ExecutionClock,
    InstrumentType,
    LabelAbsentReason,
    MarketId,
    SealViolationError,
)
from mars_titan.v15.data_pipeline.eastmoney_allowlist import (
    SEAL_DATE_ISO,
    assert_no_lookahead_columns,
)
from mars_titan.v15.data_pipeline.full_dataset_streaming_auditor import (
    DEFAULT_OVERLAY_BUDGET_BYTES,
    DEFAULT_OVERLAY_ROOT,
    DEFAULT_STATE_ROOT,
    FullDatasetAuditConfig,
    _append_only_persist_delisting_followups,
    _assert_not_holdout_path,
    _assert_overlay_disk_budget,
    _assign_v15_causal_session_preserving_civil_date,
    _build_disk_ticker_slot_index,
    _build_h1y_eval_settlement_traces,
    _build_quarantine_mask_table,
    _build_v15_dual_mask_csr_from_events,
    _compute_real_per_asset_h1y_maturity,
    _extract_canonical_accession_id,
    _extract_causal_margin_non_trading_episodes,
    _extract_col_footer_bounds,
    _format_stat_date,
    _infer_source_civil_date_iso,
    _inspect_parquet_metadata,
    _load_cn_cninfo_causal_v15,
    _load_us_etf_symbols,
    _load_us_sec_8k_causal_v15,
    _resolve_disk_event_slot_uid_and_itype,
    _resolve_entity_map_tickers_for_date,
    _run_fast_exact_v15_causal_filter,
    _synthesize_content_accession_key,
    _to_utc_ns,
    _verify_published_overlay_digests_on_disk,
    audit_stale_close_overlay_roundtrip_reader,
    build_causal_delisting_at_exit_and_followup_records,
    read_quantmind_v15_dual_mask_csr,
    refresh_inventory_and_load_audit_result,
    reverify_quantmind_csr_parquets_on_disk,
    reverify_stale_close_mask_on_disk,
    verify_bcast_chunks_against_session_store,
)
from mars_titan.v15.data_pipeline.quantmind_causal_v15 import (
    CausalNewsEventV15,
    TimestampPrecision,
    filter_and_quarantine_events_causal,
    fit_quantmind_v15_asinh_scaler,
    simhash_64,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
REPORT_PATH = REPO_ROOT / "reports" / "v15_full_dataset_1926_2026_audit.md"
V14_ROOT = resolve_sublayer_root("dataset_v14_complete")

FORBIDDEN_MODE_B_STAT_KEYS: frozenset[str] = frozenset(
    {
        "mean",
        "std",
        "variance",
        "median",
        "quantile",
        "quantiles",
        "center",
        "scale",
        "sharpe",
        "return_mean",
        "feature_mean",
        "feature_std",
        "sentiment_mean",
    }
)


def _load_json(name: str) -> dict[str, Any]:
    path = DEFAULT_OVERLAY_ROOT / name
    assert path.is_file(), f"Missing materialized overlay JSON: {path}"
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def _collect_all_keys(obj: Any) -> set[str]:
    found: set[str] = set()
    if isinstance(obj, dict):
        for k, v in obj.items():
            found.add(str(k).lower())
            found.update(_collect_all_keys(v))
    elif isinstance(obj, list):
        for item in obj:
            found.update(_collect_all_keys(item))
    return found


def test_overlays_manifest_sha256_and_disk_budget_under_300_mib() -> None:
    """All materialized overlays match SHA-256 manifest and stay strictly < 300 MiB."""
    manifest = _load_json("overlays_manifest_sha256.json")
    files = manifest["files"]
    expected_artifacts = {
        "v14_complete_172_chunk_census.json",
        "asset_uid_master_map.parquet",
        "asset_uid_master_map_audit.json",
        "delisting_quarantine_overlay.parquet",
        "delisting_post_exit_sec_followups.parquet",
        "stale_close_quarantine_mask.parquet",
        "delisting_quarantine_audit.json",
        "shifted_h1y_calendars.json",
        "eastmoney_clean_schema_audit.json",
        "quantmind_antiflood_overlay_audit.json",
        "quantmind_v15_dual_mask_csr_US.parquet",
        "quantmind_v15_dual_mask_csr_CN.parquet",
        "full_disk_mode_a_inventory.json",
        "modeB_inventory_only.json",
    }
    assert expected_artifacts.issubset(set(files.keys()))

    for fname, finfo in files.items():
        fpath = DEFAULT_OVERLAY_ROOT / fname
        assert fpath.is_file(), f"Missing overlay artifact on disk: {fpath}"
        assert fpath.stat().st_size == int(finfo["bytes"])
        assert _sha256_file(fpath) == str(finfo["sha256"])

    total_bytes = sum(p.stat().st_size for p in DEFAULT_OVERLAY_ROOT.rglob("*") if p.is_file())
    excl_manifest_bytes = sum(
        p.stat().st_size
        for p in DEFAULT_OVERLAY_ROOT.rglob("*")
        if p.is_file() and p.name != "overlays_manifest_sha256.json"
    )
    listed_sum = sum(int(finfo["bytes"]) for finfo in files.values())
    # P2-2: subtotal excluding manifest must match listed artifact sum byte-for-byte!
    assert int(manifest["total_overlay_bytes_excluding_manifest"]) == listed_sum
    assert int(manifest["total_overlay_bytes_excluding_manifest"]) == excl_manifest_bytes
    assert total_bytes > listed_sum
    assert total_bytes < DEFAULT_OVERLAY_BUDGET_BYTES, (
        f"Overlay footprint {total_bytes / (1024 * 1024):.2f} MiB >= 300 MiB ceiling"
    )

    # Defense-in-depth: refuse overlay writes inside read-only raw datasets
    with pytest.raises(ValueError, match="read-only dataset path"):
        FullDatasetAuditConfig(
            state_root=DEFAULT_STATE_ROOT,
            overlay_root=DEFAULT_STATE_ROOT / "dataset_v14_complete" / "overlays",
        )
    with pytest.raises(SealViolationError):
        _assert_not_holdout_path(DEFAULT_STATE_ROOT / "dataset_v11_holdout_2024_continuo")


def test_v14_complete_172_of_172_chunks_audited_and_bcast_decoded_p0_5() -> None:
    """Verify 172/172 chunks audited AND __bcast.npy decoded identically to SessionStore (P0-5)."""
    census = _load_json("v14_complete_172_chunk_census.json")
    tot = census["totals"]
    assert tot["n_chunks_audited"] == 172
    assert tot["all_172_chunks_audited"] is True
    assert tot["n_stores"] == 5
    assert tot["n_store_rows"] == 67_847_230
    assert tot["n_store_sessions"] == 36_787
    assert tot["n_structural_schema_drift_chunks"] == 0
    assert tot["n_chunks_5_of_6_horizons_empty"] == 172
    assert tot["all_chunks_5_of_6_empty"] is True
    assert tot["all_stores_mode_a_pre2024_clean"] is True
    assert tot["store_nan_count"] == 0
    assert tot["store_inf_count"] == 0
    assert len(tot["index_metadata_master_sha256"]) == 64

    # P0-5 exact __bcast.npy logical valid label counts (NOT dropping chunk_00001 & chunk_00005!)
    assert tot["target_valid_rows"] == 63_693_444
    us_cen = census["stores"]["US/century"]
    assert us_cen["n_rows"] == 20_644_429
    assert us_cen["target_valid_rows"] == 19_514_781
    assert math.isclose(us_cen["target_valid_rate"], 19_514_781 / 20_644_429, rel_tol=1e-12)
    assert set(us_cen["bcast_decoded_chunks"]) >= {"chunk_00001", "chunk_00005"}

    # Live cross-check against SessionStore on US/century broadcast chunks 1 & 5
    live_xcheck = verify_bcast_chunks_against_session_store(
        V14_ROOT, store_rel="US/century", chunk_ids=(1, 5)
    )
    assert live_xcheck["chunk_00001"]["session_store_target_valid"] == 400_066
    assert live_xcheck["chunk_00005"]["session_store_target_valid"] == 400_315
    assert live_xcheck == census["bcast_session_store_cross_verification"]

    expected_chunks = {
        "US/century": 52,
        "US/modern": 79,
        "CN/century": 3,
        "CN/modern": 35,
        "CRYPTO/modern": 3,
    }
    for skey, exp_n in expected_chunks.items():
        st = census["stores"][skey]
        assert st["n_chunks"] == exp_n
        assert len(st["chunks_summary"]) == exp_n
        assert st["row_count_matches_manifest"] is True
        assert st["session_count_matches_manifest"] is True
        assert st["mode_a_pre2024_clean"] is True
        assert st["n_chunks_5_of_6_horizons_empty"] == exp_n
        assert st["last_date"] < SEAL_DATE_ISO

    assert set(census["grid"].keys()) == {"US", "CN", "CRYPTO"}
    assert set(census["panels"].keys()) == {"US", "CN"}
    assert set(census["blocks"].keys()) == {"US", "CN", "CRYPTO"}


def test_asset_uid_master_map_zero_collisions_and_p0_1_cross_producer_parity() -> None:
    """Verify 0 collisions, 331->0, 15 CRYPTO_PERP, and byte-for-byte merge parity (P0-1)."""
    audit = _load_json("asset_uid_master_map_audit.json")
    pq_path = DEFAULT_OVERLAY_ROOT / "asset_uid_master_map.parquet"
    df = pq.read_table(pq_path).to_pandas()

    assert len(df) == int(audit["n_total_instruments"])
    assert len(df) >= 48_000
    assert int(df["asset_uid"].nunique()) == len(df), "Duplicate asset_uid found in master map!"
    assert int(audit["n_global_v15_uid_collisions"]) == 0
    assert int(audit["n_out_of_range_store_ids"]) == 0
    assert audit["store_to_grid_join_validated"] is True
    assert int(audit["us_century_vs_crypto_legacy_collisions"]) == 331
    assert int(audit["us_century_vs_crypto_v15_collisions"]) == 0
    assert int(audit["us_century_vs_us_modern_v15_collisions"]) == 0

    # P0-1: exact 416 CRYPTO_SPOT + 15 UM perp-only CRYPTO_PERP
    cry_brk = audit["crypto_instrument_type_breakdown"]
    assert cry_brk["n_crypto_spot"] == 416
    assert cry_brk["n_crypto_perp_only"] == 15
    cry_df = df[df["universe"] == "CRYPTO_PRE2024"]
    assert len(cry_df) == 431
    perp_rows = cry_df[cry_df["instrument_type"] == int(InstrumentType.CRYPTO_PERP)]
    spot_rows = cry_df[cry_df["instrument_type"] == int(InstrumentType.CRYPTO_SPOT)]
    assert len(perp_rows) == 15
    assert len(spot_rows) == 416
    assert {"1000RATSUSDT", "PYTHUSDT", "KASUSDT", "LUNA2USDT"}.issubset(
        set(perp_rows["canonical_symbol"].tolist())
    )

    # All UIDs strictly inside [0, 2^62 - 1] and never equal to padding -1
    assert int(df["asset_uid"].min()) >= 0
    assert int(df["asset_uid"].max()) <= ASSET_UID_MASK_62
    assert not bool((df["asset_uid"] == PADDING_ASSET_UID).any())

    # Witness #1: legacy asset_id 15400 (KF 1926-07-01 vs COMBOUSDT)
    w1_cen = df[(df["universe"] == "US_1926_CENTURY") & (df["legacy_asset_id"] == 15400)]
    w1_cry = df[(df["universe"] == "CRYPTO_PRE2024") & (df["us_modern_legacy_id"] == 15400)]
    assert len(w1_cen) == 1
    assert len(w1_cry) == 1
    assert str(w1_cen.iloc[0]["first_seen_date"]) == "1926-07-01"
    assert str(w1_cry.iloc[0]["canonical_symbol"]) == "COMBOUSDT"
    assert int(w1_cry.iloc[0]["asset_uid"]) == 0x2A79F6B41F73F69B
    assert int(w1_cen.iloc[0]["asset_uid"]) != int(w1_cry.iloc[0]["asset_uid"])

    # Direct P0-1 INDEPENDENT cross-producer parity test against scripts/merge_crypto_into_v14.py!
    # NEVER feeds master-map listing_date_iso back into merge builder — derives all dates
    # independently from raw disk stores for BOTH US (15,731) and CN (5,749)!
    scripts_dir = str(REPO_ROOT / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    from merge_crypto_into_v14 import (
        _extract_store_equity_listing_dates,
        _resolve_canonical_crypto_listing_dates,
        build_canonical_merge_registry,
    )

    us_eq_df = df[df["universe"] == "US_2000_MODERN"].sort_values("legacy_asset_id")
    cn_eq_df = df[df["universe"] == "CN_2000_MODERN"].sort_values("legacy_asset_id")
    cry_sorted = cry_df.sort_values("legacy_asset_id")

    us_grid_tks = json.loads((V14_ROOT / "grid" / "US" / "tickers.json").read_text("utf-8"))
    cn_grid_tks = json.loads((V14_ROOT / "grid" / "CN" / "tickers.json").read_text("utf-8"))
    cry_grid_tks = json.loads((V14_ROOT / "grid" / "CRYPTO" / "tickers.json").read_text("utf-8"))
    us_mod_man_path = V14_ROOT / "store" / "US" / "modern" / "manifest.json"
    cn_mod_man_path = V14_ROOT / "store" / "CN" / "modern" / "manifest.json"
    has_modern_stores = us_mod_man_path.is_file() and cn_mod_man_path.is_file()

    us_se = np.asarray(np.load(V14_ROOT / "grid" / "US" / "session_epochs.npy"), dtype=np.int64)
    cn_se = np.asarray(np.load(V14_ROOT / "grid" / "CN" / "session_epochs.npy"), dtype=np.int64)
    us_panel_stub = SimpleNamespace(
        market="US",
        session_epochs=us_se,
        symbols=tuple(cry_grid_tks),
        source_code=np.zeros((us_se.size, len(cry_grid_tks)), dtype=np.int8),
        metadata={},
    )
    cn_panel_stub = SimpleNamespace(
        market="CN",
        session_epochs=cn_se,
        symbols=tuple(cry_grid_tks),
        source_code=np.zeros((cn_se.size, len(cry_grid_tks)), dtype=np.int8),
        metadata={},
    )
    # Invoke merge_crypto_into_v14's REAL production resolver with crypto_listing_dates_iso=None!
    indep_us_cry_dates = _resolve_canonical_crypto_listing_dates(
        us_panel_stub,
        crypto_store_dir=V14_ROOT / "store" / "CRYPTO" / "modern",
        crypto_tickers_path=V14_ROOT / "grid" / "CRYPTO" / "tickers.json",
    )
    indep_cn_cry_dates = _resolve_canonical_crypto_listing_dates(
        cn_panel_stub,
        crypto_store_dir=V14_ROOT / "store" / "CRYPTO" / "modern",
        crypto_tickers_path=V14_ROOT / "grid" / "CRYPTO" / "tickers.json",
    )
    assert indep_us_cry_dates == indep_cn_cry_dates
    indep_cry_date_map = extract_canonical_crypto_listing_dates_from_store(V14_ROOT)
    assert indep_us_cry_dates == [
        indep_cry_date_map.get(str(s).strip().upper(), UNKNOWN_LISTING_DATE_TOKEN)
        for s in cry_grid_tks
    ]
    indep_perp_only = discover_binance_um_perp_only_symbols(
        cry_grid_tks,
        binance_vision_dir=DEFAULT_STATE_ROOT / "external_v13" / "binance_vision",
        v11_manifest_path=(
            DEFAULT_STATE_ROOT / "dataset_v11_crypto_24x7_pre2024" / "CRYPTO_MANIFEST.json"
        ),
    )

    reg_auditor_us = AssetRegistryV15()
    for row in (*us_eq_df.itertuples(index=False), *cry_sorted.itertuples(index=False)):
        desc = build_canonical_asset_descriptor(
            market_id=MarketId(int(row.market_id)),
            instrument_type=InstrumentType(int(row.instrument_type)),
            canonical_symbol=str(row.canonical_symbol),
            exchange_code=str(row.exchange_code),
            listing_date_iso=str(row.listing_date_iso),
            listing_epoch_id=int(row.listing_epoch_id),
            legacy_asset_id=int(row.legacy_asset_id),
        )
        rec = reg_auditor_us.register(desc)
        assert rec.asset_uid == int(row.asset_uid)
        assert rec.preimage.hex() == str(row.preimage_hex)

    reg_auditor_cn = AssetRegistryV15()
    for row in (*cn_eq_df.itertuples(index=False), *cry_sorted.itertuples(index=False)):
        desc = build_canonical_asset_descriptor(
            market_id=MarketId(int(row.market_id)),
            instrument_type=InstrumentType(int(row.instrument_type)),
            canonical_symbol=str(row.canonical_symbol),
            exchange_code=str(row.exchange_code),
            listing_date_iso=str(row.listing_date_iso),
            listing_epoch_id=int(row.listing_epoch_id),
            legacy_asset_id=int(row.legacy_asset_id),
        )
        rec = reg_auditor_cn.register(desc)
        assert rec.asset_uid == int(row.asset_uid)
        assert rec.preimage.hex() == str(row.preimage_hex)

    reg_merge_us: AssetRegistryV15 | None = None
    reg_merge_cn: AssetRegistryV15 | None = None
    if has_modern_stores:
        us_mod_man = json.loads(us_mod_man_path.read_text("utf-8"))
        cn_mod_man = json.loads(cn_mod_man_path.read_text("utf-8"))
        n_us_eq_raw = int(us_mod_man["meta"]["splits_meta"]["n_equity_tickers"])
        n_cn_eq_raw = int(cn_mod_man["meta"]["splits_meta"]["n_equity_tickers"])

        indep_us_eq_dates = _extract_store_equity_listing_dates(
            V14_ROOT / "store" / "US" / "modern", us_mod_man, n_us_eq_raw
        )
        indep_cn_eq_dates = _extract_store_equity_listing_dates(
            V14_ROOT / "store" / "CN" / "modern", cn_mod_man, n_cn_eq_raw
        )

        reg_merge_us, _, _ = build_canonical_merge_registry(
            "US",
            us_grid_tks[:n_us_eq_raw],
            cry_grid_tks,
            perp_only_symbols=indep_perp_only,
            eq_listing_dates_iso=indep_us_eq_dates,
            crypto_listing_dates_iso=indep_us_cry_dates,
        )
        reg_merge_cn, _, _ = build_canonical_merge_registry(
            "CN",
            cn_grid_tks[:n_cn_eq_raw],
            cry_grid_tks,
            perp_only_symbols=indep_perp_only,
            eq_listing_dates_iso=indep_cn_eq_dates,
            crypto_listing_dates_iso=indep_cn_cry_dates,
        )

        assert reg_merge_us.assert_shared_identity_match(reg_auditor_us) == 15_731
        assert reg_merge_cn.assert_shared_identity_match(reg_auditor_cn) == 5_749
        assert reg_merge_us.assert_shared_identity_match(reg_merge_cn) == 431

    # Explicit Pass 2A-2 Astra witnesses: COMPUSDT, CVPUSDT (CN holidays) & 1INCHUSDT (US Christmas)
    # MUST match identically in US, CN, and Master Map via canonical 24x7 UTC dates!
    for w_sym, exp_date, exp_uid in (
        ("COMPUSDT", "2020-06-25", 0x0ED29F1C9AF8F1D8),
        ("CVPUSDT", "2021-10-04", 0x017F75BDE1E58054),
    ):
        w_row = cry_df[cry_df["canonical_symbol"] == w_sym]
        assert len(w_row) == 1
        assert str(w_row.iloc[0]["listing_date_iso"]) == exp_date
        assert int(w_row.iloc[0]["asset_uid"]) == exp_uid
        assert reg_auditor_us.has_uid(exp_uid)
        assert reg_auditor_cn.has_uid(exp_uid)
        if reg_merge_us is not None and reg_merge_cn is not None:
            assert reg_merge_us.has_uid(exp_uid)
            assert reg_merge_cn.has_uid(exp_uid)
    inch_row = cry_df[cry_df["canonical_symbol"] == "1INCHUSDT"]
    assert len(inch_row) == 1
    assert str(inch_row.iloc[0]["listing_date_iso"]) == "2020-12-25"
    assert reg_auditor_us.has_uid(int(inch_row.iloc[0]["asset_uid"]))
    assert reg_auditor_cn.has_uid(int(inch_row.iloc[0]["asset_uid"]))
    if reg_merge_us is not None and reg_merge_cn is not None:
        assert reg_merge_us.has_uid(int(inch_row.iloc[0]["asset_uid"]))
        assert reg_merge_cn.has_uid(int(inch_row.iloc[0]["asset_uid"]))

    # Independent BLAKE2b(digest_size=8) recomputation parity + P2-4 positional grammar check
    for row in (w1_cen.iloc[0], w1_cry.iloc[0], df.iloc[0], df.iloc[len(df) // 2], df.iloc[-1]):
        recomputed = compute_asset_uid(
            MarketId(int(row["market_id"])),
            InstrumentType(int(row["instrument_type"])),
            str(row["permanent_sec_key"]),
            int(row["listing_epoch_id"]),
        )
        assert recomputed == int(row["asset_uid"])
        assert str(row["permanent_sec_key"]).count(":") == 2

    # Golden §12.2 vectors verified
    assert audit["golden_vectors_verified"]["A"]["computed"] == f"0x{GOLDEN_UID_A:016x}"
    assert (
        audit["golden_vectors_verified"]["KF_PORT_1540"]["computed"]
        == f"0x{GOLDEN_UID_KF_PORT_1540:016x}"
    )
    assert (
        audit["golden_vectors_verified"]["COMBOUSDT_PERP"]["computed"]
        == f"0x{GOLDEN_UID_COMBOUSDT_PERP:016x}"
    )

    # Strict Mode A < 2024-01-01 date seal (allowing explicit P2-4 'UNKNOWN' token on listing_date)
    for col in ("first_seen_date", "last_seen_date"):
        non_empty = df[col].astype(str)
        non_empty = non_empty[non_empty != ""]
        assert len(non_empty) > 0
        assert str(non_empty.max()) < SEAL_DATE_ISO
    list_dates = df["listing_date_iso"].astype(str)
    known_list = list_dates[list_dates != UNKNOWN_LISTING_DATE_TOKEN]
    assert len(known_list) > 0
    assert str(known_list.max()) < SEAL_DATE_ISO
    for d_s in known_list.iloc[::1000].tolist():
        dt.date.fromisoformat(d_s)


def test_stale_close_overlay_real_reader_roundtrip_p0_4_and_causal_sec_p1_21(
    tmp_path: Path,
) -> None:
    """Prove 218->0, 271->0, 236,371->0, AMUB 117->0 via permanent UID join (P0-4) & SEC (P1-21)."""
    audit = _load_json("delisting_quarantine_audit.json")
    assert audit["reader_join_key"] == "(market, decision_session_idx, asset_uid)"
    assert audit["reader_roundtrip_verified_from_persisted_parquet"] is True
    us = audit["us_modern"]
    assert us["reader_roundtrip_verified"] is True
    assert us["n_mask_uid_mismatches"] == 0
    assert us["n_unknown_mask_uids"] == 0
    assert us["n_rows_post_exit_flag_leaked_at_exit"] == 0
    assert us["n_exited_margin_20"] == 5565
    assert us["n_stale_fabricated_margin_before"] == 218
    assert us["n_stale_fabricated_margin_after"] == 0
    assert us["n_exited_strict_lt_T_minus_1"] == 5834
    assert us["n_stale_fabricated_strict_before"] == 271
    assert us["n_stale_fabricated_strict_after"] == 0
    assert us["n_pure_interior_stale_transitions_before"] == 236_371
    assert us["n_pure_interior_stale_transitions_after"] == 0
    assert us["amub_interior_stale_before"] == 117
    assert us["amub_interior_stale_after"] == 0

    # P0-4 POSITIVE & NEGATIVE CONTROLS: call real reader on persisted mask parquet!
    mask_pq = DEFAULT_OVERLAY_ROOT / "stale_close_quarantine_mask.parquet"
    assert mask_pq.is_file()
    if (V14_ROOT / "store" / "US" / "modern" / "manifest.json").is_file():
        us_off = audit_stale_close_overlay_roundtrip_reader(
            V14_ROOT, "US", mask_pq, apply_overlay=False, exit_margin_sessions=20
        )
        us_on = audit_stale_close_overlay_roundtrip_reader(
            V14_ROOT, "US", mask_pq, apply_overlay=True, exit_margin_sessions=20
        )
        assert us_off["n_stale_fabricated_margin"] == 218
        assert us_off["n_stale_fabricated_strict"] == 271
        assert us_off["n_pure_interior_stale_transitions"] == 236_371
        assert us_off["amub_interior_stale_count"] == 117
        assert us_on["n_stale_fabricated_margin"] == 0
        assert us_on["n_stale_fabricated_strict"] == 0
        assert us_on["n_pure_interior_stale_transitions"] == 0
        assert us_on["n_total_stale_transitions"] == 0
        assert us_on["amub_interior_stale_count"] == 0
        assert us_on["n_mask_uid_mismatches"] == 0

        # P0-4 PERMANENT-KEY MUTATION NEGATIVE CONTROL: mutate ONLY asset_uid on AABA & AMUB
        # (leaving market, legacy_asset_id, and decision_session_idx UNTOUCHED!) and prove reader
        # detects the broken permanent-key join and refuses to quarantine those cells!
        mask_df = pq.read_table(mask_pq).to_pandas()
        mut_mask = mask_df.copy()
        hit_mut = (mut_mask["market"] == "US") & (mut_mask["ticker"].isin(["AABA", "AMUB"]))
        assert int(hit_mut.sum()) >= 118
        mut_mask.loc[hit_mut, "asset_uid"] = mut_mask.loc[hit_mut, "asset_uid"] ^ 0x1
        mut_pq = tmp_path / "mutated_stale_close_mask.parquet"
        pq.write_table(pa.Table.from_pandas(mut_mask, preserve_index=False), mut_pq)
        us_mut = audit_stale_close_overlay_roundtrip_reader(
            V14_ROOT,
            "US",
            mut_pq,
            master_map_path=DEFAULT_OVERLAY_ROOT / "asset_uid_master_map.parquet",
            apply_overlay=True,
            exit_margin_sessions=20,
        )
        assert us_mut["n_mask_uid_mismatches"] == int(hit_mut.sum())
        assert us_mut["n_stale_fabricated_margin"] >= 1, (
            "Mutated AABA asset_uid must survive unquarantined!"
        )
        assert us_mut["amub_interior_stale_count"] == 117, (
            "Mutated AMUB asset_uid must survive unquarantined!"
        )

    if (V14_ROOT / "store" / "CN" / "modern" / "manifest.json").is_file():
        cn_off = audit_stale_close_overlay_roundtrip_reader(
            V14_ROOT, "CN", mask_pq, apply_overlay=False, exit_margin_sessions=20
        )
        cn_on = audit_stale_close_overlay_roundtrip_reader(
            V14_ROOT, "CN", mask_pq, apply_overlay=True, exit_margin_sessions=20
        )
        assert cn_off["n_pure_interior_stale_transitions"] == 13_968
        assert cn_on["n_pure_interior_stale_transitions"] == 0
        assert cn_on["n_total_stale_transitions"] == 0
        assert cn_on["n_mask_uid_mismatches"] == 0
        assert cn_on["n_excess_quarantine_cells"] == 0

    # Per-episode forward-only causal delisting overlay checks (P1-1: t_last + 20 confirmation!)
    df = pq.read_table(DEFAULT_OVERLAY_ROOT / "delisting_quarantine_overlay.parquet").to_pandas()
    assert len(df) == us["n_causal_margin20_episodes"]
    assert len(df) >= 5565  # includes 5,565 terminal margin-20 + interior >=20-session episodes
    assert bool(df["exited_margin_20"].all())
    assert int(df["stale_close_remaining_after_overlay"].sum()) == 0
    assert int(df["interior_stale_remaining_after_overlay"].sum()) == 0

    stale_df = df[df["stale_close_fabricated_before"]]
    assert len(stale_df) >= 218
    assert bool(stale_df["quarantined_by_v15_rule"].all())
    assert bool(
        (stale_df["absent_reason_code"] == int(LabelAbsentReason.DELIST_NO_TERMINAL_PRICE)).all()
    )
    witness_tickers = {"AABA", "ACHN", "ADSW", "QIWI", "CATC", "BOSS", "WIZ", "RESI"}
    assert witness_tickers.issubset(set(stale_df["ticker"].tolist()))

    # P0-2 & P1-7: Persisted reader receipt cryptographically bound + zero excess quarantine!
    mask_pq = DEFAULT_OVERLAY_ROOT / "stale_close_quarantine_mask.parquet"
    assert audit["reader_verified_mask_sha256"] == _sha256_file(mask_pq)
    assert us["reader_verified_mask_sha256"] == _sha256_file(mask_pq)
    assert us["n_excess_quarantine_cells"] == 0
    assert audit["cn_modern_summary"]["n_excess_quarantine_cells"] == 0
    assert audit["crypto_modern_summary"]["n_excess_quarantine_cells"] == 0
    assert us["n_exited_visible_at_last_close"] == 0
    assert us["n_causal_episodes_visible_at_confirmation"] == len(df)
    assert us["n_base_rows_shifted_by_post_exit_filing"] == 0

    # P1-1 & P1-21: Base episodes are strictly causally confirmed at t_last + 20 (> last_close)!
    assert bool((df["exit_confirmed_session_idx"] == df["last_traded_session_idx"] + 20).all())
    assert bool((df["exit_confirmation_ts_ns"] > df["last_traded_close_ts_ns"]).all())
    assert bool((df["delist_evidence_matured_ts_ns"] == df["exit_confirmation_ts_ns"]).all())
    assert bool((df["at_exit_evidence_matured_ts_ns"] == df["exit_confirmation_ts_ns"]).all())
    assert bool((df["delist_evidence_matured_ts_ns"] < SEAL_CUTOFF_TS_NS).all())
    for forbidden_post_col in (
        "has_sec_8k_103_post_exit",
        "has_sec_8k_301_post_exit",
        "has_sec_8k_201_post_exit",
        "sec_evidence_is_post_exit",
    ):
        assert forbidden_post_col not in df.columns
    max_flag_avail = np.maximum.reduce(
        [
            df["sec_8k_103_avail_ts_ns"].to_numpy(dtype=np.int64),
            df["sec_8k_301_avail_ts_ns"].to_numpy(dtype=np.int64),
            df["sec_8k_201_avail_ts_ns"].to_numpy(dtype=np.int64),
            df["sec_filing_avail_ts_ns"].to_numpy(dtype=np.int64),
        ]
    )
    confirm_arr = df["exit_confirmation_ts_ns"].to_numpy(dtype=np.int64)
    assert bool((max_flag_avail <= confirm_arr).all())
    with_sec = df[df["sec_filing_avail_ts_ns"] > 0]
    assert len(with_sec) > 0
    assert bool((with_sec["sec_filing_avail_ts_ns"] <= with_sec["exit_confirmation_ts_ns"]).all())
    assert bool((with_sec["sec_filing_avail_ts_ns"] < SEAL_CUTOFF_TS_NS).all())

    # Separate append-only post-confirmation SEC 8-K follow-up artifact carries strictly > confirm!
    fup_pq = DEFAULT_OVERLAY_ROOT / "delisting_post_exit_sec_followups.parquet"
    assert fup_pq.is_file()
    fup_df = pq.read_table(fup_pq).to_pandas()
    assert len(fup_df) == us["n_post_exit_sec_followup_records"]
    assert audit["followup_append_only_ledger"]["append_only_monotonic_verified"] is True
    if len(fup_df) > 0:
        assert bool((fup_df["followup_avail_ts_ns"] > fup_df["exit_confirmation_ts_ns"]).all())
        assert bool((fup_df["followup_avail_ts_ns"] < SEAL_CUTOFF_TS_NS).all())
        assert bool((fup_df["followup_delay_days"] > 0.0).all())

    # P1-21 unit check: entity_map [valid_from, valid_to] strictly filters recycled/expired tickers!
    d2000 = (dt.date(2000, 1, 1) - dt.date(1970, 1, 1)).days
    d2010 = (dt.date(2010, 12, 31) - dt.date(1970, 1, 1)).days
    d2011 = (dt.date(2011, 1, 1) - dt.date(1970, 1, 1)).days
    d2020 = (dt.date(2020, 12, 31) - dt.date(1970, 1, 1)).days
    ivs = [("OLDTK", d2000, d2010), ("NEWTK", d2011, d2020)]
    d2008 = (dt.date(2008, 6, 15) - dt.date(1970, 1, 1)).days
    d2015 = (dt.date(2015, 6, 15) - dt.date(1970, 1, 1)).days
    d2022 = (dt.date(2022, 6, 15) - dt.date(1970, 1, 1)).days
    assert _resolve_entity_map_tickers_for_date(ivs, event_day=d2008, filing_day=d2008) == {"OLDTK"}
    assert _resolve_entity_map_tickers_for_date(ivs, event_day=d2015, filing_day=d2015) == {"NEWTK"}
    assert _resolve_entity_map_tickers_for_date(ivs, event_day=d2022, filing_day=d2022) == set()

    # 3-tier DLRET + P1-6/P1-21 transparent 4-arm sensitivity sweep denominators
    assert set(df["dlret_tier"].unique().tolist()).issubset({1, 2, 3})
    assert bool((df["p_ruin_prior"] >= 0.0).all() and (df["p_ruin_prior"] <= 1.0).all())
    assert bool(np.allclose(df["dlret_prior_minus_30pct"].to_numpy(), -0.30, atol=1e-12))
    assert bool(np.allclose(df["dlret_prior_minus_55pct"].to_numpy(), -0.55, atol=1e-12))
    assert bool(np.allclose(df["dlret_wipeout_minus_100pct"].to_numpy(), -1.00, atol=1e-12))
    assert bool(df["is_ruin_terminal_wipeout"].all())

    sweep = us["four_arm_sensitivity_sweep"]
    assert set(sweep.keys()) == {
        "calibrated_prior",
        "prior_minus_30pct",
        "prior_minus_55pct",
        "wipeout_minus_100pct",
    }
    for arm in sweep.values():
        assert arm["n_finite"] + arm["n_unknown"] == arm["n_total"] == len(df)
    cal_arm = sweep["calibrated_prior"]
    assert cal_arm["n_unknown"] > 0
    assert cal_arm["full_population_mean_dlret_fp64"] is None
    assert cal_arm["conditional_mean_finite_only"] is not None
    assert (
        cal_arm["full_inventory_mean_if_unknown_wipeout"]
        < cal_arm["full_inventory_mean_if_unknown_minus_55pct"]
    )
    assert sweep["wipeout_minus_100pct"]["n_ruin_terminal"] == len(df)
    assert sweep["wipeout_minus_100pct"]["n_unknown"] == 0

    # Foreign-key integrity against asset_uid_master_map.parquet and Mode A seal
    master_uids = set(
        pq.read_table(DEFAULT_OVERLAY_ROOT / "asset_uid_master_map.parquet", columns=["asset_uid"])[
            "asset_uid"
        ].to_pylist()
    )
    assert set(df["asset_uid"].tolist()).issubset(master_uids)
    assert str(df["exit_confirmed_date"].max()) < SEAL_DATE_ISO
    assert str(df["last_traded_date"].max()) < SEAL_DATE_ISO
    assert str(df["first_traded_date"].max()) < SEAL_DATE_ISO


def test_shifted_h1y_theoretical_vs_real_per_asset_maturity_p1_20() -> None:
    """Verify theoretical grid H_1Y calendars AND real per-asset annual maturity counts (P1-20)."""
    cal_doc = _load_json("shifted_h1y_calendars.json")
    assert cal_doc["all_calendars_120_120_252_verified"] is True
    assert cal_doc["calendar_scope"] == "theoretical_grid_calendar_plus_real_per_asset_maturity"
    cals = cal_doc["theoretical_grid_calendars"]
    assert set(cals.keys()) == {"US_1926", "US_2000", "CN_1990", "CN_2000", "CRYPTO_PRE2024"}

    for cname, cal in cals.items():
        assert cal["calendar_scope"] == "theoretical_grid_calendar"
        assert cal["calendar_basis"] == "THEORETICAL_GRID_ONLY"
        assert cal["is_theoretical_grid_only"] is True
        assert cal["val"]["n_decisions"] == 120, f"{cname} val != 120"
        assert cal["cal"]["n_decisions"] == 120, f"{cname} cal != 120"
        assert cal["eval"]["n_decisions"] == 252, f"{cname} eval != 252"
        assert cal["train"]["n_decisions"] > 0
        assert cal["embargo_sessions"] == 5
        assert cal["strictly_pre_2024"] is True
        assert int(cal["max_label_avail_ts_ns"]) < SEAL_CUTOFF_TS_NS
        assert str(cal["last_theoretical_exit_date_iso"]) < SEAL_DATE_ISO

        phases = (cal["train"], cal["val"], cal["cal"], cal["eval"])
        for p in phases:
            assert int(p["max_label_avail_ts_ns"]) < SEAL_CUTOFF_TS_NS
            assert str(p["last_exit_date_iso"]) < SEAL_DATE_ISO
        for prev_p, next_p in zip(phases[:-1], phases[1:], strict=True):
            gap = int(next_p["start_idx"]) - int(prev_p["last_exit_idx"]) - 1
            assert gap >= 5, f"{cname} embargo gap {gap} < 5"

    assert cals["US_1926"]["total_pre2024_sessions"] == 25_648
    assert cals["US_2000"]["total_pre2024_sessions"] == 6_037
    assert cals["CN_2000"]["total_pre2024_sessions"] == 5_816
    assert cals["CRYPTO_PRE2024"]["total_pre2024_sessions"] == 3_393
    assert cals["CRYPTO_PRE2024"]["horizon_steps"] == 365
    assert cals["CRYPTO_PRE2024"]["total_maturity_shift"] == 366

    # P0-1 & P1-20: Honest realized per-asset annual maturity under daily-close observation clock!
    per_asset = cal_doc["per_asset_h1y_maturity"]
    assert set(per_asset.keys()) == {"US_2000", "CN_2000", "CRYPTO_PRE2024"}
    for mkey, pmat in per_asset.items():
        assert pmat["survivor_price_observation_clock"] == "session_close_ts_ns(exit_session)"
        assert len(pmat["eval_asset_settlement_traces"]) > 0
        for pname in ("train", "val", "cal", "eval"):
            ph = pmat["phases"][pname]
            total_cells = ph["n_total_traded_decisions"]
            sum_parts = (
                ph["n_eligible_survivor_matured"]
                + ph["n_untradeable_entry"]
                + ph["n_untradeable_exit_gap"]
                + ph["n_delisted_dlret_tier1_observed"]
                + ph["n_delisted_dlret_tier2_imputed_matured"]
                + ph["n_delisted_unobserved_settlement_tier3"]
                + ph["n_immature_post_seal"]
            )
            assert sum_parts == total_cells, f"{mkey}/{pname}: {sum_parts} != {total_cells}"
            assert ph["accounting_conserved"] is True
            assert ph["n_eligible_survivor_matured"] > 0
            assert ph["strictly_pre_2024"] is True
            assert int(ph["max_realized_label_avail_ts_ns"]) < SEAL_CUTOFF_TS_NS
            if mkey == "CRYPTO_PRE2024" and pname == "eval":
                # P0-1: Crypto 2023-12-31 close matures at 2024-01-01T00:00:00Z == SEAL -> immature!
                assert ph["n_immature_post_seal"] >= 158
            else:
                assert ph["n_immature_post_seal"] == 0
            # CN and CRYPTO have NO settlement feed on disk -> 0 assumed Tier-2 matured cells!
            if mkey in ("CN_2000", "CRYPTO_PRE2024"):
                assert ph["n_delisted_dlret_tier2_imputed_matured"] == 0

    # Verify explicit immature boundary traces on CRYPTO 2023-12-31 close!
    cry_imm_traces = [
        tr
        for tr in per_asset["CRYPTO_PRE2024"]["eval_asset_settlement_traces"]
        if tr["classification"] == "immature_post_seal"
    ]
    assert len(cry_imm_traces) > 0
    for tr in cry_imm_traces:
        assert tr["scheduled_exit_date"] == "2023-12-31"
        assert int(tr["label_avail_ts_ns"]) == SEAL_CUTOFF_TS_NS
        # Pass 4A-FDA P0-1: Excluded post-seal exit prices MUST be redacted (None)!
        assert tr["price_exit"] is None
        assert tr["exit_price_redacted_post_seal"] is True
    # CN and CRYPTO early exits are accounted honestly under delisted_unobserved_settlement_tier3
    assert (
        sum(
            per_asset["CN_2000"]["phases"][p]["n_delisted_unobserved_settlement_tier3"]
            for p in ("train", "val", "cal", "eval")
        )
        > 0
    )
    assert (
        sum(
            per_asset["CRYPTO_PRE2024"]["phases"][p]["n_delisted_unobserved_settlement_tier3"]
            for p in ("train", "val", "cal", "eval")
        )
        > 0
    )
    for mkey in ("CN_2000", "CRYPTO_PRE2024"):
        for tr in per_asset[mkey]["eval_asset_settlement_traces"]:
            assert tr["classification"] != "delisted_dlret_tier2_imputed_matured"
            if tr["classification"] == "delisted_unobserved_settlement_tier3":
                assert tr["label_avail_ts_ns"] is None
    # US_2000 MUST reflect real delisted / exit-gap cells rather than assuming 100% survival
    us_eval = per_asset["US_2000"]["phases"]["eval"]
    assert (
        us_eval["n_delisted_dlret_tier2_imputed_matured"]
        + us_eval["n_delisted_unobserved_settlement_tier3"]
    ) > 0

    # P1-20 survivor settlement-clock negative control: adding a 10-day settlement lag on CRYPTO
    # pushes late-December exits past 2024-01-01Z -> MUST be marked n_immature_post_seal > 0!
    cry_ep = np.asarray(
        np.load(V14_ROOT / "grid" / "CRYPTO" / "session_epochs.npy", allow_pickle=False),
        dtype=np.int64,
    )
    cry_cal = build_shifted_h1y_pre2024_calendar(
        cry_ep,
        MarketId.CRYPTO_24X7,
        n_val=120,
        n_cal=120,
        n_eval=252,
        embargo_sessions=5,
        execution_clock=ExecutionClock.NEXT_OPEN,
    )
    # P0-1 producer-level close-vs-open seal contrast on real CRYPTO store:
    # Under daily-close observation (default), 2023-12-31 matures at 2024-01-01Z (immature >= 158);
    # under NEXT_OPEN override (opening price), 2023-12-31 00:00Z < SEAL (0 immature)!
    cry_close_live = _compute_real_per_asset_h1y_maturity(
        V14_ROOT,
        "CRYPTO",
        cry_cal,
        price_field_clock=ExecutionClock.CLOSE_TO_CLOSE_LEGACY,
    )
    cry_open_live = _compute_real_per_asset_h1y_maturity(
        V14_ROOT,
        "CRYPTO",
        cry_cal,
        price_field_clock=ExecutionClock.NEXT_OPEN,
    )
    assert cry_close_live["phases"]["eval"]["n_immature_post_seal"] >= 158
    assert cry_open_live["phases"]["eval"]["n_immature_post_seal"] == 0
    assert (
        cry_close_live["phases"]["eval"]["n_eligible_survivor_matured"]
        < cry_open_live["phases"]["eval"]["n_eligible_survivor_matured"]
    )
    assert cry_close_live["phases"]["eval"]["max_realized_label_avail_ts_ns"] < SEAL_CUTOFF_TS_NS

    cry_lagged = _compute_real_per_asset_h1y_maturity(
        V14_ROOT,
        "CRYPTO",
        cry_cal,
        settlement_lag_ns=10 * 86_400 * 1_000_000_000,
    )
    assert (
        cry_lagged["phases"]["eval"]["n_immature_post_seal"]
        > per_asset["CRYPTO_PRE2024"]["phases"]["eval"]["n_immature_post_seal"]
    )
    assert (
        cry_lagged["phases"]["eval"]["n_eligible_survivor_matured"]
        < per_asset["CRYPTO_PRE2024"]["phases"]["eval"]["n_eligible_survivor_matured"]
    )
    assert cry_lagged["phases"]["eval"]["strictly_pre_2024"] is True


def test_eastmoney_clean_schema_p1_10_zero_surviving_future_or_mutable_columns() -> None:
    """Verify 100% Eastmoney CN parquets audited with 0 surviving cols & 0 notice violations."""
    em = _load_json("eastmoney_clean_schema_audit.json")
    assert em["n_core_pit_carry_tables_audited"] == 3
    assert em["total_surviving_forbidden_columns"] == 0
    assert em["total_notice_date_ordering_violations"] == 0
    assert em["total_denylisted_leakage_columns_stripped"] >= 16

    core = em["core_pit_carry_tables"]
    div = core["dividends"]
    buy = core["buybacks"]
    cap = core["share_capital"]

    for col in ("D10_CLOSE_ADJCHRATE", "BD10_CLOSE_ADJCHRATE", "D30_CLOSE_ADJCHRATE"):
        assert col in div["stripped_denylisted"]
        assert col not in div["kept_columns"]
    assert "EX_DIVIDEND_DAYS" in div["stripped_denylisted"]
    assert "ASSIGN_PROGRESS" in div["stripped_denylisted"]

    for col in (
        "RCHANGE1DCP",
        "RCHANGE20DCP_CP",
        "RCHANGE20DC_CP",
        "RCHANGE20DC",
        "RCHANGE20DCP",
        "REPURPROGRESS",
        "FINISHDATE",
        "UPDATEDATE",
    ):
        assert col in buy["stripped_denylisted"]
        assert col not in buy["kept_columns"]

    for kind, tbl in (("dividends", div), ("buybacks", buy), ("share_capital", cap)):
        assert_no_lookahead_columns(tbl["kept_columns"], table_kind=kind)
        assert tbl["n_surviving_forbidden_columns"] == 0
        assert tbl["n_notice_date_ordering_violations"] == 0
        for req_clk in ("announcement_date", "avail_date", "avail_ts_ns", "disclosure_edition"):
            assert req_clk in tbl["kept_columns"]
        for d_bounds in tbl["clean_mode_a_date_bounds"].values():
            if d_bounds["max_date"] is not None:
                assert str(d_bounds["max_date"]) < SEAL_DATE_ISO

    # Item #9 + P1-6 physical Mode A disk verification of regenerated cn_eastmoney_sanitized
    assert em["all_required_sanitized_tables_present"] is True
    assert em["missing_required_sanitized_tables"] == []
    mat_san = em.get("materialized_sanitized_parquets", {})
    assert set(mat_san.keys()) >= {"dividends", "buybacks", "buybacks_outcome", "share_capital"}
    for kind, m_rec in mat_san.items():
        assert m_rec["present"] is True
        assert m_rec["rows"] > 0, f"Empty sanitized table {kind}"
        assert m_rec["n_seal_violations"] == 0
        assert m_rec["n_surviving_forbidden_columns"] == 0
        assert m_rec["n_notice_date_ordering_violations"] == 0
        assert str(m_rec["max_avail_date"]) < SEAL_DATE_ISO


def test_quantmind_v15_dual_clock_and_dual_mask_csr_readback_p1_22() -> None:
    """Verify leak-free H_1Y train fit, 24-ch mask readback, accredited scope & honest Gate_QM_3."""
    qm = _load_json("quantmind_antiflood_overlay_audit.json")
    assert qm["replay_engine"] == "v15_dual_clock_4band_simhash_and_mask_shape_2_asinh_csr"
    assert qm["input_parquet_inventory"]["n_parquets_scanned"] > 0

    comb = qm["combined_strict_gate_qm3_verdict"]
    assert comb["n_cells_total"] == 144
    assert comb["n_cells_passed"] + comb["n_cells_failed"] == 144
    assert comb["all_markets_eras_sat_lt_0_5pct"] is True
    assert comb["all_markets_eras_low_support_fallback_lt_5pct"] is True

    unaccredited_macro_srcs = {
        "us_gdelt",
        "us_wire_bloomberg_macro",
        "us_wire_reuters_macro",
        "cn_eastmoney_macro",
    }

    for mkt, exp_leg_drop, exp_v14_sat_min in (("US", 855_413, 0.23), ("CN", 1_379, 0.47)):
        m_doc = qm[mkt]
        leg = m_doc["legacy_v14_flood_wipeout"]
        v15a = m_doc["v15_dual_clock_antiflood_recovery"]
        v14_s = m_doc["v14_legacy_saturation_before"]
        v15_s = m_doc["v15_dual_mask_csr_gate_qm3"]

        assert leg["n_events_flood_dropped"] == exp_leg_drop
        assert v15a["n_events_flood_dropped"] == 0
        assert v15a["accounting_conserved"] is True
        assert v15a["dedup_lineage_conserved"] is True
        assert v15a["n_dedup_lineage_children"] == v15a["n_dedup_with_lineage"]
        # P1-5: Persisted inspectable dedup_lineage summary on disk
        lin_sum = v15a["dedup_lineage_summary"]
        assert lin_sum["n_parent_events"] == v15a["n_dedup_lineage_parents"]
        assert lin_sum["n_discarded_child_events"] == v15a["n_dedup_with_lineage"]
        assert len(lin_sum["top_clusters_sample"]) > 0
        assert len(lin_sum["deterministic_first_clusters_sample"]) > 0
        # P1-3 & P1-5: Direct causal SEC 8-K & CNINFO loader receipts
        prim_st = m_doc["causal_primary_loader_stats"]
        if mkt == "US":
            assert prim_st["us_sec_8k_causal_v15"]["events"] > 500_000
            assert prim_st["us_sec_8k_causal_v15"]["n_knowledge_date_later_than_accepted"] > 0
        else:
            assert prim_st["cn_cninfo_causal_v15"]["events"] > 1_000_000
            assert prim_st["cn_cninfo_causal_v15"]["n_with_statutory_announcement_id"] > 1_000_000
        total_acc = (
            v15a["n_primaries_kept"]
            + v15a["n_emitted_news"]
            + v15a["n_dedup_with_lineage"]
            + v15a["n_quarantined"]
            + v15a["n_rejected_causality"]
        )
        assert total_acc == v15a["n_in"]
        assert math.isclose(v15a["primary_preservation_in_flood_rate"], 1.0)
        assert (
            v15a["legacy_flood_cells_breakdown"]["primaries_recovered"]
            == leg["protected_primaries_wiped_total"]
        )
        # Item #5 (P1-19): ZERO unaccredited macro sources admitted into kept_by_source!
        assert not (set(v15a["kept_by_source"].keys()) & unaccredited_macro_srcs)

        # Item #8: Strict shifted H_1Y train-only scaler fit (0 val/cal/eval sessions leaked!)
        assert v15_s["n_val_sessions_in_scaler_fit"] == 0
        assert v15_s["n_cal_sessions_in_scaler_fit"] == 0
        assert v15_s["n_eval_sessions_in_scaler_fit"] == 0
        assert v15_s["fit_last_session_date"] < v15_s["h1y_val_start_date"]
        assert v15_s["h1y_val_start_date"] < v15_s["h1y_cal_start_date"]
        assert v15_s["h1y_cal_start_date"] < v15_s["h1y_eval_start_date"]

        # Item #3: Strict < 0.5% (< 0.005) saturation, real per-era fallback & const+Spearman
        assert v14_s["ch19_saturation_rate"] > exp_v14_sat_min
        assert v15_s["mask_shape"] == [2]
        assert v15_s["ch19_scale"] >= 0.05
        assert v15_s["ch20_scale"] >= 0.05
        full_sp = v15_s["full_span"]
        assert full_sp["ch19_sat_rate_active"] < 0.005
        assert full_sp["ch20_sat_rate_active"] < 0.005
        assert full_sp["n_channels_sat_lt_0_5pct"] == 24
        assert full_sp["ch19_iqr_z_active_fit_support"] >= 0.25
        ch19_info = full_sp["channels"]["qm_decay_sentiment_1d"]
        assert ch19_info["spearman_raw_vs_z_active"] >= 0.90
        assert ch19_info["spearman_const_control"] == 0.0
        assert ch19_info["mad_z_const_control"] == 0.0
        assert ch19_info["preserves_signal_vs_const_control"] is True

        assert set(v15_s["by_era"].keys()) == {"2000_2009", "2010_2017", "2018_2023"}
        for era_k, era_d in v15_s["by_era"].items():
            assert era_d["n_rows"] > 0, f"{mkt}/{era_k} has 0 V15 CSR rows"
            assert era_d["ch19_sat_rate_active"] < 0.005
            assert era_d["ch20_sat_rate_active"] < 0.005
            assert era_d["n_channels_sat_lt_0_5pct"] == 24
            assert era_d["era_low_support_fallback_rate"] < 0.05

        # Item #7: Independent round-trip readback across ALL 24 channels (incl. ch18 & ch19..23!)
        csr_p = DEFAULT_OVERLAY_ROOT / f"quantmind_v15_dual_mask_csr_{mkt}.parquet"
        assert csr_p.is_file()
        rb = read_quantmind_v15_dual_mask_csr(csr_p)
        assert rb["mask_shape"] == [2]
        assert rb["n_rows"] > 10_000
        assert rb["max_session_epoch"] < PRE_2024_EPOCH_DAY
        assert rb["n_event_day_double_bit_rows"] > 0
        assert rb["n_carry_only_rows"] > 0
        assert rb["ch0_17_raw_carry_only_violations"] == 0
        assert rb["ch0_17_z_carry_only_violations"] == 0
        assert rb["ch18_inactive_z_violations"] == 0
        assert rb["ch19_23_inactive_z_violations"] == 0
        assert rb["all_24ch_inactive_z_violations"] == 0
        assert rb["ch19_nonzero_on_double_bit_rows"] > 0


def test_fast_4band_simhash_filter_matches_reference_quantmind_causal_v15() -> None:
    """Verify 4-band SimHash filter matches quantmind_causal_v15 bit-for-bit (sh64==0 & lineage)."""
    base_ts = 1_680_000_000_000_000_000  # 2023-03-28 UTC
    sec = 1_000_000_000
    assert simhash_64("!") == 0
    assert simhash_64("executive ids") == 0x0001080000000000
    assert (simhash_64("executive ids") ^ 0).bit_count() == 2

    # Verify SEC 8-K row-ordinal stripping collapses exact duplicates while preserving amendments
    assert (
        _extract_canonical_accession_id("us_sec_8k", "8k|XYZ|0001-23-0001|10", "fb")
        == "8k|XYZ|0001-23-0001"
    )
    assert (
        _extract_canonical_accession_id("us_sec_8k", "8k|XYZ|0001-23-0002|11", "fb")
        == "8k|XYZ|0001-23-0002"
    )

    events = [
        # Protected primary SEC 8-K + distinct amendment + exact duplicate accession
        CausalNewsEventV15(
            source="us_sec_8k",
            event_id="sec_1",
            accession_id=_extract_canonical_accession_id(
                "us_sec_8k", "8k|XYZ|0001-23-0001|0", "sec_1"
            ),
            headline="Company XYZ files Item 1.03 bankruptcy",
            pub_ts_ns=base_ts,
            arrival_ts_ns=base_ts + 5 * sec,
            market="US",
            ticker="XYZ",
            is_filing=True,
            precision=TimestampPrecision.SECOND,
        ),
        CausalNewsEventV15(
            source="us_sec_8k",
            event_id="sec_1_amend",
            accession_id=_extract_canonical_accession_id(
                "us_sec_8k", "8k|XYZ|0001-23-0002|1", "sec_1_amend"
            ),
            headline="Company XYZ files Item 1.03 bankruptcy",
            pub_ts_ns=base_ts + 60 * sec,
            arrival_ts_ns=base_ts + 65 * sec,
            market="US",
            ticker="XYZ",
            is_filing=True,
            precision=TimestampPrecision.SECOND,
        ),
        CausalNewsEventV15(
            source="us_sec_8k",
            event_id="sec_1_dup",
            accession_id=_extract_canonical_accession_id(
                "us_sec_8k", "8k|XYZ|0001-23-0001|99", "sec_1_dup"
            ),
            headline="Company XYZ files Item 1.03 bankruptcy",
            pub_ts_ns=base_ts + 70 * sec,
            arrival_ts_ns=base_ts + 75 * sec,
            market="US",
            ticker="XYZ",
            is_filing=True,
            precision=TimestampPrecision.SECOND,
        ),
        # Astra Item #6 exact sh64 == 0 counterexample: 5 tickers with "!" (sh64=0), then 6th
        # ticker with "executive ids" (sh64=0x0001080000000000, Hamming=2) MUST be quarantined!
        *[
            CausalNewsEventV15(
                source="us_fnspid",
                event_id=f"zero_sh_{i}",
                headline="!",
                pub_ts_ns=base_ts + (10 + i) * sec,
                market="US",
                ticker=f"ZTK{i}",
                precision=TimestampPrecision.SECOND,
            )
            for i in range(5)
        ],
        CausalNewsEventV15(
            source="us_fnspid",
            event_id="exec_ids_6th",
            headline="executive ids",
            pub_ts_ns=base_ts + 20 * sec,
            market="US",
            ticker="ZTK5",
            precision=TimestampPrecision.SECOND,
        ),
        # Scraper fan-out across 7 tickers (first 5 accepted, 6th & 7th quarantined!)
        *[
            CausalNewsEventV15(
                source="us_fnspid",
                event_id=f"fan_{i}",
                headline="Market wrap tech stocks rally strongly today after inflation report",
                pub_ts_ns=base_ts + (100 + i) * sec,
                market="US",
                ticker=f"TK{i}",
                precision=TimestampPrecision.SECOND,
            )
            for i in range(7)
        ],
        # Same-ticker exact duplicate within 24h (deduped with parent lineage!)
        CausalNewsEventV15(
            source="us_fnspid",
            event_id="fan_0_dup",
            headline="Market wrap tech stocks rally strongly today after inflation report",
            pub_ts_ns=base_ts + 200 * sec,
            market="US",
            ticker="TK0",
            precision=TimestampPrecision.SECOND,
        ),
        # Accredited macro FOMC event (kept!) vs unaccredited GDELT macro (quarantined!)
        CausalNewsEventV15(
            source="us_fomc",
            event_id="fomc_1",
            headline="Federal Reserve holds policy rate steady",
            pub_ts_ns=base_ts + 300 * sec,
            market="US",
            ticker=None,
            is_macro=True,
            precision=TimestampPrecision.SECOND,
        ),
        CausalNewsEventV15(
            source="us_gdelt",
            event_id="gdelt_unacc_1",
            headline="macro geopolitical conflict economic activity",
            pub_ts_ns=base_ts + 310 * sec,
            market="US",
            ticker=None,
            is_macro=True,
            precision=TimestampPrecision.SECOND,
        ),
        # Mode A post-2024 seal violation (rejected!)
        CausalNewsEventV15(
            source="us_fnspid",
            event_id="post_2024",
            headline="Future 2024 headline",
            pub_ts_ns=SEAL_CUTOFF_TS_NS + 1000,
            market="US",
            ticker="AAPL",
            precision=TimestampPrecision.SECOND,
        ),
    ]
    ref = filter_and_quarantine_events_causal(
        events,
        seal_ts_ns=SEAL_CUTOFF_TS_NS,
        max_fanout_tickers=5,
        scraper_cap_per_ticker_24h=50,
    )
    fast_acc, fast_acct, _, _, fast_quar, fast_lineage = _run_fast_exact_v15_causal_filter(
        events,
        seal_ts_ns=SEAL_CUTOFF_TS_NS,
        max_fanout_tickers=5,
        scraper_cap_per_ticker_24h=50,
    )
    assert "exec_ids_6th" in fast_quar, "6th ticker with Hamming=2 to 5x sh64==0 MUST quarantine!"
    assert "gdelt_unacc_1" in fast_quar, "Unaccredited macro source MUST route to quarantine!"
    assert [e.event_id for e in fast_acc] == [e.event_id for e in ref.accepted_events]
    assert fast_lineage == ref.dedup_lineage
    for k in (
        "n_in",
        "n_primaries_kept",
        "n_emitted_news",
        "n_dedup_with_lineage",
        "n_quarantined",
        "n_rejected_causality",
        "n_events_flood_dropped",
    ):
        assert fast_acct[k] == ref.accounting[k], (
            f"Mismatch on {k}: {fast_acct[k]} != {ref.accounting[k]}"
        )


def test_quantmind_p1_18_p1_19_civil_date_mixed_year_seal_and_uid_keying() -> None:
    """Verify CN Dec 18 00:00 CST -> Dec 19 T+1, mixed-year Dec 29->Jan 2/3 seal, and UID keying."""
    # 1. CN Shanghai midnight date-only notice (2023-12-18 00:00:00+08:00 = 2023-12-17 16:00:00Z)
    # MUST map strictly to 2023-12-19 (T+1), NEVER 2023-12-18!
    cn_epochs = np.asarray(
        np.load(V14_ROOT / "grid" / "CN" / "session_epochs.npy", allow_pickle=False),
        dtype=np.int64,
    )
    shanghai_midnight_ns = int(
        dt.datetime(2023, 12, 18, 0, 0, 0, tzinfo=dt.timezone(dt.timedelta(hours=8))).timestamp()
        * 1e9
    )
    ev_cn = CausalNewsEventV15(
        source="cn_cninfo_disclosures",
        event_id="cn_dec18_midnight",
        headline="company announces earnings guidance",
        pub_ts_ns=shanghai_midnight_ns,
        market="CN",
        ticker="600519.SH",
        precision=TimestampPrecision.DATE_ONLY_SHIFTED_T_PLUS_1,
        is_filing=True,
    )
    s_idx = _assign_v15_causal_session_preserving_civil_date(
        ev_cn, session_epochs=cn_epochs, market="CN"
    )
    assert s_idx >= 0
    mapped_date = (dt.date(1970, 1, 1) + dt.timedelta(days=int(cn_epochs[s_idx]))).isoformat()
    assert mapped_date == "2023-12-19", f"Expected T+1 2023-12-19, got {mapped_date}"

    # 2. Mixed-year fixture [2023-12-28, 2023-12-29, 2024-01-02, 2024-01-03, 2024-01-04]:
    # Event emitting on Dec 29 MUST halt carry strictly before Jan 2 / Jan 3 (0 post-seal rows!)
    mixed_dates = [
        dt.date(2023, 12, 28),
        dt.date(2023, 12, 29),
        dt.date(2024, 1, 2),
        dt.date(2024, 1, 3),
        dt.date(2024, 1, 4),
    ]
    mixed_epochs = np.array([(d - dt.date(1970, 1, 1)).days for d in mixed_dates], dtype=np.int64)
    ev_dec28 = CausalNewsEventV15(
        source="us_news_benzinga",
        event_id="dec28_ev",
        headline="AAPL beats strong quarterly earnings",
        pub_ts_ns=int(dt.datetime(2023, 12, 28, 15, 0, tzinfo=dt.UTC).timestamp() * 1e9),
        market="US",
        ticker="AAPL",
        instrument_type="SINGLE_STOCK_US",
        asset_uid=1001,
        precision=TimestampPrecision.SECOND,
    )
    csr_m = _build_v15_dual_mask_csr_from_events(
        [ev_dec28],
        session_epochs=mixed_epochs,
        tickers=["AAPL"],
        uid_by_legacy_id={0: 1001},
        market="US",
        instrument_types=["SINGLE_STOCK_US"],
        seal_ts_ns=SEAL_CUTOFF_TS_NS,
    )
    assert csr_m["session_idx"].tolist() == [1], (
        "Only 2023-12-29 (idx 1) may emit; 0 Jan 2024 carry!"
    )
    assert csr_m["n_carry_rows_blocked_by_seal"] >= 1

    # 3. Instrument-type & asset_uid keying isolation (P1-19): same ticker across 2 instrument types
    ev_eq = CausalNewsEventV15(
        source="us_news_benzinga",
        event_id="same_tk_eq",
        headline="XYZ equity strong rally",
        pub_ts_ns=int(dt.datetime(2023, 12, 28, 15, 0, tzinfo=dt.UTC).timestamp() * 1e9),
        market="US",
        ticker="XYZ",
        instrument_type="SINGLE_STOCK_US",
        asset_uid=2001,
        precision=TimestampPrecision.SECOND,
    )
    ev_etf = CausalNewsEventV15(
        source="us_news_benzinga",
        event_id="same_tk_etf",
        headline="XYZ ETF plunge warning",
        pub_ts_ns=int(dt.datetime(2023, 12, 28, 15, 0, tzinfo=dt.UTC).timestamp() * 1e9),
        market="US",
        ticker="XYZ",
        instrument_type="INDEX_ETF_HEDGE",
        asset_uid=2002,
        precision=TimestampPrecision.SECOND,
    )
    csr_iso = _build_v15_dual_mask_csr_from_events(
        [ev_eq, ev_etf],
        session_epochs=mixed_epochs[:2],
        tickers=["XYZ", "XYZ"],
        uid_by_legacy_id={0: 2001, 1: 2002},
        market="US",
        instrument_types=["SINGLE_STOCK_US", "INDEX_ETF_HEDGE"],
        seal_ts_ns=SEAL_CUTOFF_TS_NS,
    )
    assert sorted(csr_iso["asset_uids"].tolist()) == [2001, 2002]

    # 4. Ambiguous multi-UID same-(market, instrument_type, ticker) without UID fails closed!
    ev_amb = CausalNewsEventV15(
        source="us_news_benzinga",
        event_id="ambig_tk",
        headline="XYZ recycled ticker ambiguous news",
        pub_ts_ns=int(dt.datetime(2023, 12, 28, 15, 0, tzinfo=dt.UTC).timestamp() * 1e9),
        market="US",
        ticker="XYZ",
        instrument_type="SINGLE_STOCK_US",
        asset_uid=None,
        precision=TimestampPrecision.SECOND,
    )
    csr_amb = _build_v15_dual_mask_csr_from_events(
        [ev_amb],
        session_epochs=mixed_epochs[:2],
        tickers=["XYZ", "XYZ"],
        uid_by_legacy_id={0: 3001, 1: 3002},
        market="US",
        instrument_types=["SINGLE_STOCK_US", "SINGLE_STOCK_US"],
        seal_ts_ns=SEAL_CUTOFF_TS_NS,
    )
    assert csr_amb["n_events_blocked_ambiguous_ticker"] == 1
    assert csr_amb["features"].shape[0] == 0

    # 5. Custom session_cutoff_ts_ns contradicting post-seal civil date MUST raise ValueError!
    dec29_open_ns = int(dt.datetime(2023, 12, 29, 14, 30, tzinfo=dt.UTC).timestamp() * 1e9)
    dec28_open_ns = int(dt.datetime(2023, 12, 28, 14, 30, tzinfo=dt.UTC).timestamp() * 1e9)
    with pytest.raises(ValueError, match="contradicts"):
        _build_v15_dual_mask_csr_from_events(
            [ev_dec28],
            session_epochs=mixed_epochs[:3],
            tickers=["AAPL"],
            uid_by_legacy_id={0: 1001},
            market="US",
            instrument_types=["SINGLE_STOCK_US"],
            session_cutoff_ts_ns=[dec28_open_ns, dec29_open_ns, dec29_open_ns],
            seal_ts_ns=SEAL_CUTOFF_TS_NS,
        )


def test_mode_a_footer_inventory_p2_3_and_strict_mode_b_isolation(tmp_path: Path) -> None:
    """Verify explicit Parquet footer method, P2-1 accurate period bounds, and Mode B isolation."""
    ma = _load_json("full_disk_mode_a_inventory.json")
    mb = _load_json("modeB_inventory_only.json")

    assert ma["mode_b_excluded_strictly"] is True
    assert ma["inventory_method"] == "parquet_footer_and_date_column_metadata_only"
    assert ma["totals"]["n_unverified_bound_parquets"] == 0
    assert ma["unverified_bound_parquets"] == []
    assert ma["totals"]["n_undated_static_reference_tables"] == 7
    assert ma["totals"]["n_undated_static_reference_tables"] == len(
        ma["undated_static_reference_tables"]
    )
    for dname in ma["datasets"]:
        assert "holdout_2024" not in dname.lower()

    # P2-1: Verify crypto 1y/1mo/1w period parquets report accurate 2023-12-31 upper bound!
    v11_pqs = {
        p["relpath"]: p
        for p in ma["datasets"]["dataset_v11_crypto_24x7_pre2024"].get("parquets", [])
    }
    for rel_p in (
        "CRYPTO/precios_multiresolucion/1y/all_years.parquet",
        "CRYPTO/precios_multiresolucion/1mo/all_months.parquet",
        "CRYPTO/precios_multiresolucion/1w/all_weeks.parquet",
    ):
        assert rel_p in v11_pqs
        assert v11_pqs[rel_p]["min_date"] == "2014-09-17"
        assert v11_pqs[rel_p]["max_date"] == "2023-12-31"

    # P2-1 unit test: partial row-group footer stats MUST fail closed & return (None, None)!
    rg0_stats = SimpleNamespace(
        has_null_count=True, null_count=0, has_min_max=True, min="2020-01-01", max="2020-12-31"
    )
    rg1_missing = SimpleNamespace(has_null_count=True, null_count=0, has_min_max=False)
    rg0_stub = SimpleNamespace(
        num_rows=10, column=lambda _idx: SimpleNamespace(statistics=rg0_stats)
    )
    rg1_stub = SimpleNamespace(
        num_rows=10, column=lambda _idx: SimpleNamespace(statistics=rg1_missing)
    )
    partial_md = SimpleNamespace(num_row_groups=2, row_group=lambda i: (rg0_stub, rg1_stub)[i])
    assert _extract_col_footer_bounds(partial_md, 0, "session_date") == (None, None)

    # Real disk parquet without RG stats falls back cleanly to column scan (incl. last_date!)
    p_nostat = tmp_path / "no_rg_stats.parquet"
    pq.write_table(
        pa.table(
            {
                "first_date": ["2020-01-01", "2023-01-01"],
                "last_date": ["2020-12-31", "2023-12-31"],
                "val": [1, 2],
            }
        ),
        p_nostat,
        write_statistics=False,
    )
    pf_ns = pq.ParquetFile(p_nostat)
    assert _extract_col_footer_bounds(pf_ns.metadata, 0, "first_date") == (None, None)
    meta_ns = _inspect_parquet_metadata(p_nostat)
    assert meta_ns["date_bound_status"] == "verified_date_col_scan"
    assert meta_ns["min_date"] == "2020-01-01"
    assert meta_ns["max_date"] == "2023-12-31"

    # Verify reuters_2006_2013 date bounds resolved via effective_session_date (NOT free-text!)
    reuters = [
        p
        for info in ma["datasets"].values()
        for p in info.get("parquets", [])
        if p["relpath"].endswith("reuters_2006_2013.parquet")
    ]
    assert len(reuters) == 3
    for r_entry in reuters:
        assert r_entry["date_col"] == "effective_session_date"
        assert r_entry["date_bound_status"] == "verified_footer_stats"
        assert r_entry["min_date"] == "2006-10-23"
        assert r_entry["max_date"] == "2013-11-20"

    # Verify real US 1m 1992-1999 bars are audited
    us1m = ma["us_1m_1992_1999_bars_highlight"]
    assert us1m["n_files"] == 8
    assert us1m["total_rows_1992_1999"] > 600_000_000

    # Verify Mode B is metadata/row-counts/date-bounds ONLY with ZERO feature statistics
    assert mb["mixed_into_mode_a"] is False
    assert mb["isolation_policy"] == "METADATA_ROW_COUNTS_DATE_BOUNDS_ONLY_ZERO_FEATURE_STATS"
    assert set(mb["holdout_datasets"].keys()) == {
        "dataset_v11_holdout_2024_continuo",
        "dataset_v11_holdout_2024_crypto",
        "dataset_v11_holdout_2024_moderno",
    }
    mb_keys = _collect_all_keys(mb)
    leaked_stat_keys = mb_keys & FORBIDDEN_MODE_B_STAT_KEYS
    assert not leaked_stat_keys, f"Feature statistic keys leaked into Mode B: {leaked_stat_keys}"


def test_generated_markdown_audit_report_complete_and_grounded() -> None:
    """Verify generated 1926-2026 Markdown report is complete AND dynamically rendered (P0-4)."""
    assert REPORT_PATH.is_file(), f"Missing audit report: {REPORT_PATH}"
    text = REPORT_PATH.read_text(encoding="utf-8")
    for token in (
        "172/172",
        "67,847,230",
        "63,693,444",
        "19,514,781",
        "331 -> 0",
        "CRYPTO_PERP",
        "218 -> 0",
        "117 -> 0",
        "THEORETICAL_GRID_ONLY",
        "delisted_unobserved_settlement_tier3",
        "TIER3_RUIN_OR_UNOBSERVED",
        "mask_shape=[2]",
        "strict_all_144_cells_passed",
        "855,413",
        "parquet_footer_and_date_column_metadata_only",
        "modeB_inventory_only.json",
        "< 300 MiB",
    ):
        assert token in text, f"Expected real metric token {token!r} missing from audit report"

    # P0-4 negative control: mutating reader results MUST dynamically change report headings/status!
    scripts_dir = str(REPO_ROOT / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    from v15_full_dataset_census_and_overlay import render_full_dataset_audit_markdown

    manifest = _load_json("overlays_manifest_sha256.json")
    base_res = {
        "elapsed_seconds": 1.0,
        "overlay_root": str(DEFAULT_OVERLAY_ROOT),
        "total_overlay_bytes": int(manifest["total_overlay_bytes_excluding_manifest"]),
        "total_overlay_mib": round(
            int(manifest["total_overlay_bytes_excluding_manifest"]) / (1024 * 1024), 3
        ),
        "v14_census": _load_json("v14_complete_172_chunk_census.json"),
        "uid_audit": _load_json("asset_uid_master_map_audit.json"),
        "delist_audit": _load_json("delisting_quarantine_audit.json"),
        "h1y_calendars": _load_json("shifted_h1y_calendars.json"),
        "eastmoney_audit": _load_json("eastmoney_clean_schema_audit.json"),
        "quantmind_audit": _load_json("quantmind_antiflood_overlay_audit.json"),
        "mode_a_inventory": _load_json("full_disk_mode_a_inventory.json"),
        "mode_b_inventory": _load_json("modeB_inventory_only.json"),
        "written_files": manifest["files"],
    }
    broken_res = copy.deepcopy(base_res)
    broken_res["delist_audit"]["us_modern"]["n_stale_fabricated_margin_after"] = 5
    broken_res["delist_audit"]["us_modern"]["reader_roundtrip_verified"] = False
    broken_md = render_full_dataset_audit_markdown(broken_res)
    assert "## 3. Stale-Close Quarantine Mask Overlay (`218 -> 5` Reader-FAILED)" in broken_md
    assert "## 3. Stale-Close Quarantine Mask Overlay (`218 -> 0` Reader-Verified)" not in broken_md

    # P2-3: Dynamic val/cal/eval overlap counts & measured Gate_QM_3 breakdown (zero literals!)
    ov_res = copy.deepcopy(base_res)
    ov_res["quantmind_audit"]["US"]["v15_dual_mask_csr_gate_qm3"][
        "n_val_sessions_in_scaler_fit"
    ] = 3
    ov_res["quantmind_audit"]["US"]["v15_dual_mask_csr_gate_qm3"][
        "n_cal_sessions_in_scaler_fit"
    ] = 2
    ov_res["quantmind_audit"]["US"]["v15_dual_mask_csr_gate_qm3"][
        "n_eval_sessions_in_scaler_fit"
    ] = 1
    ov_md = render_full_dataset_audit_markdown(ov_res)
    assert "`3` val / `2` cal / `1` eval sessions leaked" in ov_md
    # Ensure report does NOT inaccurately claim CN ch17 is zero on >75% of event-day rows
    assert "Sparse taxonomy/filing/dispersion channels (`ch00..11, 16, 17`) are zero" not in text
    assert "Strict `Gate_QM_3` Measured Failure-Reason Breakdown" in text


def test_pass3a_p0_2_changed_mask_refresh_and_p1_6_fail_closed_cli_gates(tmp_path: Path) -> None:
    """Verify P0-2 live changed-mask refresh rejection & P1-6 fail-closed CLI gates + exit 1."""
    scripts_dir = str(REPO_ROOT / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    from v15_full_dataset_census_and_overlay import (
        evaluate_domain3_certification_gates,
        render_full_dataset_audit_markdown,
    )
    from v15_full_dataset_census_and_overlay import main as cli_main

    # 1. P0-2 LIVE CHANGED-MASK REFRESH NEGATIVE CONTROL:
    # Copy materialized overlay dir to tmp_path, mutate ONLY AABA & AMUB asset_uids in
    # stale_close_quarantine_mask.parquet, and run refresh + CLI main -> MUST fail closed!
    if (V14_ROOT / "store" / "US" / "modern" / "manifest.json").is_file() and (
        V14_ROOT / "store" / "CN" / "modern" / "manifest.json"
    ).is_file():
        ov_copy = tmp_path / "ov_copy"
        ov_copy.mkdir(parents=True)
        for p in DEFAULT_OVERLAY_ROOT.iterdir():
            if p.is_file():
                shutil.copy2(p, ov_copy / p.name)

        mask_p = ov_copy / "stale_close_quarantine_mask.parquet"
        mdf = pq.read_table(mask_p).to_pandas()
        hit = (mdf["market"] == "US") & (mdf["ticker"].isin(["AABA", "AMUB"]))
        assert int(hit.sum()) >= 118
        mdf.loc[hit, "asset_uid"] = mdf.loc[hit, "asset_uid"] ^ 0x1
        pq.write_table(pa.Table.from_pandas(mdf, preserve_index=False), mask_p)

        # Even with always_reverify_stale_close_mask=False, SHA-256 mismatch MUST force live re-run!
        cfg_mut = FullDatasetAuditConfig(state_root=DEFAULT_STATE_ROOT, overlay_root=ov_copy)
        ref_mut = refresh_inventory_and_load_audit_result(
            cfg_mut, always_reverify_stale_close_mask=False
        )
        us_m = ref_mut["delist_audit"]["us_modern"]
        assert us_m["reader_roundtrip_verified"] is False
        assert us_m["amub_interior_stale_after"] == 117
        assert us_m["n_stale_fabricated_margin_after"] >= 1
        assert us_m["n_mask_uid_mismatches"] == int(hit.sum())
        assert ref_mut["delist_audit"]["reader_verified_mask_sha256"] == _sha256_file(mask_p)

        mut_md = render_full_dataset_audit_markdown(ref_mut)
        assert "Reader-FAILED" in mut_md
        assert "Reader-Verified" not in mut_md

        # CLI main() MUST return non-zero exit code 1 on hard FAIL!
        rep_mut = tmp_path / "mut_report.md"
        rc = cli_main(
            [
                "--state-root",
                str(DEFAULT_STATE_ROOT),
                "--overlay-root",
                str(ov_copy),
                "--report-path",
                str(rep_mut),
                "--refresh-inventory-and-report",
            ]
        )
        assert rc == 1
        assert "Reader-FAILED" in rep_mut.read_text(encoding="utf-8")

    # 2. P0-2 STALE-HASH RENDER & GATE GUARD (even without running refresh!)
    manifest = _load_json("overlays_manifest_sha256.json")
    clean_res = {
        "elapsed_seconds": 1.0,
        "overlay_root": str(DEFAULT_OVERLAY_ROOT),
        "total_overlay_bytes": int(manifest["total_overlay_bytes_excluding_manifest"]),
        "total_overlay_mib": round(
            int(manifest["total_overlay_bytes_excluding_manifest"]) / (1024 * 1024), 3
        ),
        "v14_census": _load_json("v14_complete_172_chunk_census.json"),
        "uid_audit": _load_json("asset_uid_master_map_audit.json"),
        "delist_audit": _load_json("delisting_quarantine_audit.json"),
        "h1y_calendars": _load_json("shifted_h1y_calendars.json"),
        "eastmoney_audit": _load_json("eastmoney_clean_schema_audit.json"),
        "quantmind_audit": _load_json("quantmind_antiflood_overlay_audit.json"),
        "mode_a_inventory": _load_json("full_disk_mode_a_inventory.json"),
        "mode_b_inventory": _load_json("modeB_inventory_only.json"),
        "written_files": copy.deepcopy(manifest["files"]),
    }
    clean_gates = evaluate_domain3_certification_gates(clean_res)
    assert clean_gates["all_non_qm3_gates_ok"] is True
    assert clean_gates["overall_certification_status"] in (
        "PASS",
        "CONDITIONAL_STRICT_GATE_QM3_FAIL",
    )

    hash_mismatch_res = copy.deepcopy(clean_res)
    hash_mismatch_res["written_files"]["stale_close_quarantine_mask.parquet"]["sha256"] = "0" * 64
    hm_gates = evaluate_domain3_certification_gates(hash_mismatch_res)
    assert hm_gates["gate_stale_close_mask_sha256_bound"] is False
    assert hm_gates["gate_stale_close_reader_passed"] is False
    assert hm_gates["overall_certification_status"] == "FAIL"
    assert "Reader-FAILED (HASH MISMATCH)" in render_full_dataset_audit_markdown(hash_mismatch_res)

    # 3. P1-6 ASTRA V8 MISSING-EVIDENCE WITNESSES -> EVERY ONE MUST FAIL CLOSED ("FAIL")!
    # (a) Missing Eastmoney physical file record
    em_miss = copy.deepcopy(clean_res)
    del em_miss["eastmoney_audit"]["materialized_sanitized_parquets"]["dividends"]
    g_em = evaluate_domain3_certification_gates(em_miss)
    assert g_em["gate_eastmoney_clean_and_notice_order_passed"] is False
    assert g_em["overall_certification_status"] == "FAIL"

    # (b) Missing CN 24-ch mask readback counter (NEVER default missing to 0!)
    cn_miss = copy.deepcopy(clean_res)
    del cn_miss["quantmind_audit"]["CN"]["v15_dual_mask_csr_gate_qm3"][
        "persisted_dual_mask_csr_receipt"
    ]["readback_all_24ch_inactive_z_violations"]
    g_cn = evaluate_domain3_certification_gates(cn_miss)
    assert g_cn["gate_quantmind_24ch_mask_readback_passed"] is False
    assert g_cn["overall_certification_status"] == "FAIL"

    # (c) Nonzero val or cal overlap (previously ignored because only eval was checked!)
    for ov_key in (
        "n_val_sessions_in_scaler_fit",
        "n_cal_sessions_in_scaler_fit",
        "n_eval_sessions_in_scaler_fit",
    ):
        ov_bad = copy.deepcopy(clean_res)
        ov_bad["quantmind_audit"]["US"]["v15_dual_mask_csr_gate_qm3"][ov_key] = 1
        g_ov = evaluate_domain3_certification_gates(ov_bad)
        assert g_ov["gate_quantmind_zero_val_cal_eval_fit_leak_passed"] is False
        assert g_ov["overall_certification_status"] == "FAIL"


def test_pass3a_p1_3_sec_loader_p1_4_uid_dedup_macro_p1_5_null_acc_p2_1_gt32mb(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify P1-3 SEC clock/intervals, P1-4 UID dedup & macro isolation, P1-5 keys, P2-1 >32MiB."""
    # 1. P1-3 + P1-5: Direct causal US SEC 8-K loader preserves max(accepted_at, knowledge_date),
    # [valid_from, valid_to] historical CIK->ticker intervals, and null-accession content hashing!
    sec_dir = tmp_path / "us_sec_8k"
    sec_dir.mkdir(parents=True)
    pq.write_table(
        pa.table(
            {
                "cik": ["0000001234", "0000001234"],
                "ticker": ["OLDT", "NEWT"],
                "valid_from": [dt.date(2000, 1, 1), dt.date(2015, 1, 1)],
                "valid_to": [dt.date(2014, 12, 31), dt.date(2022, 12, 31)],
            }
        ),
        sec_dir / "entity_map.parquet",
    )
    t_acc_1 = dt.datetime(2010, 5, 10, 21, 0, 0, tzinfo=dt.UTC)
    t_know_1 = dt.datetime(2010, 5, 11, 13, 30, 0, tzinfo=dt.UTC)  # later than accepted_at!
    t_acc_2 = dt.datetime(2018, 6, 1, 15, 0, 0, tzinfo=dt.UTC)
    t_acc_3 = dt.datetime(2023, 8, 1, 15, 0, 0, tzinfo=dt.UTC)  # past valid_to -> dropped!
    pq.write_table(
        pa.table(
            {
                "cik": ["0000001234", "0000001234", "0000001234", "0000001234"],
                "accession_no": ["0001-10-0001", None, None, "0001-23-9999"],
                "accepted_at": [t_acc_1, t_acc_2, t_acc_2, t_acc_3],
                "knowledge_date": [t_know_1, t_acc_2, t_acc_2, t_acc_3],
                "filing_date": [
                    dt.date(2010, 5, 10),
                    dt.date(2018, 6, 1),
                    dt.date(2018, 6, 1),
                    dt.date(2023, 8, 1),
                ],
                "report_date": [
                    dt.date(2010, 5, 9),
                    dt.date(2018, 6, 1),
                    dt.date(2018, 6, 1),
                    dt.date(2023, 8, 1),
                ],
                "items_raw": ["2.02", "1.03", "2.01", "2.02"],
                "primary_document_description": [
                    "Q1 earnings",
                    "Bankruptcy petition",
                    "Merger completion",
                    "Expired CIK",
                ],
            }
        ),
        sec_dir / "filings.parquet",
    )
    sec_evs, sec_st = _load_us_sec_8k_causal_v15(
        sec_dir,
        tickers=["OLDT", "NEWT"],
        tick_to_id={"OLDT": 0, "NEWT": 1},
        uid_by_legacy_id={0: 7001, 1: 7002},
    )
    assert len(sec_evs) == 3
    assert sec_st["n_knowledge_date_later_than_accepted"] == 1
    assert sec_st["n_dropped_by_entity_interval"] == 1
    assert sec_st["n_null_accession_content_hashed"] == 2
    assert sec_evs[0].ticker == "OLDT"
    assert sec_evs[0].asset_uid == 7001
    assert sec_evs[0].pub_ts_ns == int(t_know_1.timestamp() * 1e9)
    assert sec_evs[0].accession_id == "8k|OLDT|0001-10-0001"
    # Two null-accession filings on NEWT with different items/descriptions MUST NOT collide!
    assert sec_evs[1].ticker == "NEWT" and sec_evs[2].ticker == "NEWT"
    assert sec_evs[1].accession_id is not None and sec_evs[2].accession_id is not None
    assert "sha256:" in sec_evs[1].accession_id and "sha256:" in sec_evs[2].accession_id
    assert sec_evs[1].accession_id != sec_evs[2].accession_id
    # Direct helper check on Astra null-accession witness ("8k|XYZ|None|12" vs "8k|XYZ|None|98")
    k_a = _extract_canonical_accession_id(
        "us_sec_8k",
        "8k|XYZ|None|12",
        "ev_12",
        ticker="XYZ",
        pub_ts_ns=1_680_000_000_000_000_000,
        headline="Item 1.03 bankruptcy filing",
    )
    k_b = _extract_canonical_accession_id(
        "us_sec_8k",
        "8k|XYZ|None|98",
        "ev_98",
        ticker="XYZ",
        pub_ts_ns=1_680_000_000_000_000_000,
        headline="Item 2.02 quarterly earnings release",
    )
    assert k_a != "8k|XYZ|None" and k_b != "8k|XYZ|None" and k_a != k_b

    # 2. P1-5: Direct CNINFO loader preserves statutory announcement_id & CST midnight T+1!
    cn_dir = tmp_path / "cninfo_monthly"
    cn_dir.mkdir(parents=True)
    cst = dt.timezone(dt.timedelta(hours=8))
    ms_mid = int(dt.datetime(2023, 12, 18, 0, 0, 0, tzinfo=cst).timestamp() * 1000)
    ms_intra = int(dt.datetime(2023, 12, 18, 10, 15, 0, tzinfo=cst).timestamp() * 1000)
    pq.write_table(
        pa.table(
            {
                "announcement_id": ["16368455", None],
                "sec_code": ["600592", "600592"],
                "announcement_time_ms": [ms_mid, ms_intra],
                "announcement_date_cst": ["2023-12-18", "2023-12-18"],
                "announcement_title": ["年度业绩预告", "重大合同中标公告"],
            }
        ),
        cn_dir / "cninfo_2023-12.parquet",
    )
    cn_evs, cn_st = _load_cn_cninfo_causal_v15(
        cn_dir,
        tickers=["600592.SH"],
        tick_to_id={"600592.SH": 0},
        uid_by_legacy_id={0: 8001},
    )
    assert len(cn_evs) == 2
    assert cn_st["n_with_statutory_announcement_id"] == 1
    assert cn_st["n_null_announcement_id_hashed"] == 1
    assert cn_evs[0].accession_id == "cninfo|600592.SH|16368455"
    assert cn_evs[0].precision == TimestampPrecision.DATE_ONLY_SHIFTED_T_PLUS_1
    assert cn_evs[0].civil_date == "2023-12-18"
    assert cn_evs[1].accession_id is not None and "sha256:" in cn_evs[1].accession_id
    assert cn_evs[1].precision == TimestampPrecision.SECOND

    # 3. P1-4(a): Reused ticker with two distinct asset_uids NEVER cross-deduplicates!
    base_ts = int(dt.datetime(2023, 12, 28, 15, 0, tzinfo=dt.UTC).timestamp() * 1e9)
    ev_u1 = CausalNewsEventV15(
        source="us_fnspid",
        event_id="reused_u1",
        headline="XYZ announces major restructuring and guidance update",
        pub_ts_ns=base_ts,
        market="US",
        ticker="XYZ",
        instrument_type="SINGLE_STOCK_US",
        asset_uid=9001,
        precision=TimestampPrecision.SECOND,
    )
    ev_u2 = CausalNewsEventV15(
        source="us_fnspid",
        event_id="reused_u2",
        headline="XYZ announces major restructuring and guidance update",
        pub_ts_ns=base_ts + 60_000_000_000,
        market="US",
        ticker="XYZ",
        instrument_type="SINGLE_STOCK_US",
        asset_uid=9002,
        precision=TimestampPrecision.SECOND,
    )
    acc_u, acct_u, _, _, _, _ = _run_fast_exact_v15_causal_filter(
        [ev_u1, ev_u2], seal_ts_ns=SEAL_CUTOFF_TS_NS
    )
    assert len(acc_u) == 2
    assert acct_u["n_dedup_with_lineage"] == 0

    # 4. P1-4(b): Macro accumulation keyed strictly by (session_idx, market, instrument_type)
    # so a SINGLE_STOCK_US macro event NEVER leaks asinh(log1p(1)) = 0.647043 into an ETF row!
    d28 = (dt.date(2023, 12, 28) - dt.date(1970, 1, 1)).days
    d29 = (dt.date(2023, 12, 29) - dt.date(1970, 1, 1)).days
    se = np.array([d28, d29], dtype=np.int64)
    ev_stk = CausalNewsEventV15(
        source="us_news_benzinga",
        event_id="stk_ev",
        headline="Company AAA reports solid quarterly earnings",
        pub_ts_ns=int(dt.datetime(2023, 12, 28, 14, 0, tzinfo=dt.UTC).timestamp() * 1e9),
        market="US",
        ticker="AAA",
        instrument_type="SINGLE_STOCK_US",
        asset_uid=6001,
        precision=TimestampPrecision.SECOND,
    )
    ev_etf = CausalNewsEventV15(
        source="us_news_benzinga",
        event_id="etf_ev",
        headline="Fund SPY experiences normal index rebalancing volume",
        pub_ts_ns=int(dt.datetime(2023, 12, 28, 14, 0, tzinfo=dt.UTC).timestamp() * 1e9),
        market="US",
        ticker="SPY",
        instrument_type="INDEX_ETF_HEDGE",
        asset_uid=6002,
        precision=TimestampPrecision.SECOND,
    )
    ev_mac_stk = CausalNewsEventV15(
        source="us_fomc",
        event_id="fomc_stk_only",
        headline="Federal Reserve holds policy rate steady",
        pub_ts_ns=int(dt.datetime(2023, 12, 28, 14, 5, tzinfo=dt.UTC).timestamp() * 1e9),
        market="US",
        ticker=None,
        instrument_type="SINGLE_STOCK_US",
        is_macro=True,
        precision=TimestampPrecision.SECOND,
    )
    csr_mix = _build_v15_dual_mask_csr_from_events(
        [ev_stk, ev_etf, ev_mac_stk],
        session_epochs=se,
        tickers=["AAA", "SPY"],
        uid_by_legacy_id={0: 6001, 1: 6002},
        market="US",
        instrument_types=["SINGLE_STOCK_US", "INDEX_ETF_HEDGE"],
        seal_ts_ns=SEAL_CUTOFF_TS_NS,
    )
    ev_m = csr_mix["mask"][:, 0] == 1
    stk_row = csr_mix["features"][ev_m & (csr_mix["asset_uids"] == 6001)]
    etf_row = csr_mix["features"][ev_m & (csr_mix["asset_uids"] == 6002)]
    assert stk_row.shape == (1, 24) and etf_row.shape == (1, 24)
    assert math.isclose(float(stk_row[0, 18]), math.asinh(math.log1p(1.0)), abs_tol=1e-5)
    assert float(etf_row[0, 18]) == 0.0, "Stock-scoped macro event leaked into ETF row!"

    # 4b. Pass 5A-2 #1790 parity fixes:
    # (i) Market aliases US_EQ / CN_A enforce exact local timezone (never falling back to UTC!)
    d_jun5 = (dt.date(2023, 6, 5) - dt.date(1970, 1, 1)).days
    us_bad_utc = int(dt.datetime(2023, 6, 5, 2, 0, tzinfo=dt.UTC).timestamp() * 1e9)
    cn_bad_utc = int(dt.datetime(2023, 6, 5, 17, 0, tzinfo=dt.UTC).timestamp() * 1e9)
    with pytest.raises(ValueError, match="contradicts"):
        _build_v15_dual_mask_csr_from_events(
            [],
            session_epochs=np.array([d_jun5], dtype=np.int64),
            tickers=["AAPL"],
            uid_by_legacy_id={0: 0x1192001181E8213C},
            market="US_EQ",
            session_cutoff_ts_ns=[us_bad_utc],
            seal_ts_ns=SEAL_CUTOFF_TS_NS,
        )
    with pytest.raises(ValueError, match="contradicts"):
        _build_v15_dual_mask_csr_from_events(
            [],
            session_epochs=np.array([d_jun5], dtype=np.int64),
            tickers=["600519.SH"],
            uid_by_legacy_id={0: 7777},
            market="CN_A",
            session_cutoff_ts_ns=[cn_bad_utc],
            seal_ts_ns=SEAL_CUTOFF_TS_NS,
        )
    # (ii) EQUITY_CS canonicalizes to SINGLE_STOCK_US AND ordinary single-stock "inflation"
    # headline MUST leave ch18 == 0.0 (5A-P0-4: ONLY accredited MACRO_ROOT activates ch18!)
    aapl_uid = 0x1192001181E8213C
    ev_aapl_infl = CausalNewsEventV15(
        source="us_news_benzinga",
        event_id="aapl_eq_cs_infl",
        headline="Apple CEO discusses inflation and central bank interest rate impact on iPhone",
        pub_ts_ns=int(dt.datetime(2023, 12, 28, 14, 0, tzinfo=dt.UTC).timestamp() * 1e9),
        market="US_EQ",
        ticker="AAPL",
        instrument_type="EQUITY_CS",
        asset_uid=aapl_uid,
        precision=TimestampPrecision.SECOND,
    )
    csr_eqcs = _build_v15_dual_mask_csr_from_events(
        [ev_aapl_infl],
        session_epochs=se,
        tickers=["AAPL"],
        uid_by_legacy_id={0: aapl_uid},
        market="US",
        instrument_types=["SINGLE_STOCK_US"],
        seal_ts_ns=SEAL_CUTOFF_TS_NS,
    )
    assert csr_eqcs["n_mapped_asset"] == 1
    ev_aapl_row = csr_eqcs["features"][csr_eqcs["mask"][:, 0] == 1]
    assert ev_aapl_row.shape == (1, 24)
    assert float(ev_aapl_row[0, 18]) == 0.0, (
        "5A-P0-4 violation: single-stock 'inflation' headline activated ch18!"
    )

    # 5. P2-1: Partial-footer missing-stats column scan MUST NOT be bypassed for > 32 MiB files!
    big_pq = tmp_path / "simulated_gt_32mib_partial_stats.parquet"
    pq.write_table(
        pa.table(
            {
                "first_date": ["2023-01-01", "2023-06-01"],
                "last_date": ["2023-12-31", "2024-03-15"],
                "val": [1, 2],
            }
        ),
        big_pq,
        write_statistics=["first_date"],  # last_date has NO footer stats!
    )
    real_stat = Path.stat

    def _fake_gt32m_stat(self_p: Path, *a: Any, **kw: Any) -> Any:
        st_r = real_stat(self_p, *a, **kw)
        if self_p == big_pq:
            return SimpleNamespace(st_size=64 * 1024 * 1024, st_mode=st_r.st_mode)
        return st_r

    monkeypatch.setattr(Path, "stat", _fake_gt32m_stat)
    meta_big = _inspect_parquet_metadata(big_pq)
    assert meta_big["bytes"] == 64 * 1024 * 1024
    assert meta_big["min_date"] == "2023-01-01"
    assert meta_big["max_date"] == "2024-03-15", (
        "P2-1 regression: >32 MiB file skipped missing-stats last_date scan!"
    )
    assert meta_big["date_bound_status"] == "verified_date_col_scan"


# ---------------------------------------------------------------------------
# Permanent Bug-to-Property & Implicit-Invariants Suite (#1694 & #1696)
# ---------------------------------------------------------------------------


class TestDomain3BugToPropertyAndImplicitInvariants:
    """Deterministic Hypothesis property tests generalizing every fixed Domain 3 bug class."""

    @settings(derandomize=True, max_examples=60, deadline=None, database=None)
    @given(
        sym=st.from_regex(r"[A-Z0-9]{2,8}USDT", fullmatch=True),
        day_int=st.integers(min_value=16_330, max_value=PRE_2024_EPOCH_DAY - 1),
        is_perp=st.booleans(),
        us_legacy=st.integers(min_value=0, max_value=50_000),
        cn_legacy=st.integers(min_value=0, max_value=50_000),
    )
    def test_prop_p0_1_crypto_uid_market_and_legacy_id_invariance(
        self,
        sym: str,
        day_int: int,
        is_perp: bool,
        us_legacy: int,
        cn_legacy: int,
    ) -> None:
        """P0-1 invariant: canonical 24x7 crypto UID is invariant to target market & legacy ID."""
        d_iso = (dt.date(1970, 1, 1) + dt.timedelta(days=day_int)).isoformat()
        d_us = build_crypto_asset_descriptor(
            sym, listing_date_iso=d_iso, is_perp_only=is_perp, legacy_asset_id=us_legacy
        )
        d_cn = build_crypto_asset_descriptor(
            sym, listing_date_iso=d_iso, is_perp_only=is_perp, legacy_asset_id=cn_legacy
        )
        d_flip = build_crypto_asset_descriptor(
            sym, listing_date_iso=d_iso, is_perp_only=not is_perp, legacy_asset_id=us_legacy
        )
        assert d_us.asset_uid == d_cn.asset_uid
        assert d_us.preimage == d_cn.preimage
        assert 0 <= d_us.asset_uid <= ASSET_UID_MASK_62
        assert d_us.asset_uid != PADDING_ASSET_UID
        assert d_us.asset_uid != d_flip.asset_uid

    @settings(derandomize=True, max_examples=80, deadline=None, database=None)
    @given(
        intervals=st.lists(
            st.tuples(
                st.sampled_from(["AAA", "BBB", "CCC", "DDD"]),
                st.one_of(st.none(), st.integers(min_value=-15_000, max_value=19_700)),
                st.one_of(st.none(), st.integers(min_value=-15_000, max_value=19_700)),
            ),
            min_size=1,
            max_size=6,
        ),
        event_day=st.integers(min_value=-15_000, max_value=19_722),
        filing_lag=st.integers(min_value=0, max_value=60),
        at_exit_offsets=st.lists(st.integers(min_value=-300, max_value=0), min_size=0, max_size=3),
        post_exit_offsets=st.lists(st.integers(min_value=1, max_value=180), min_size=1, max_size=3),
        item_code=st.sampled_from(["1.03", "3.01", "2.01"]),
    )
    def test_prop_p1_21_entity_interval_and_immutable_at_exit_sec_producer(
        self,
        intervals: list[tuple[str, int | None, int | None]],
        event_day: int,
        filing_lag: int,
        at_exit_offsets: list[int],
        post_exit_offsets: list[int],
        item_code: str,
    ) -> None:
        """P1-1 / P1-21 / P2-4 invariant: calls ACTUAL production delisting builder directly!

        Proves: (a) entity_map [vf, vt] filtering matches exact set spec; (b) adding arbitrary
        post-exit SEC 8-K filings (+1..+180d) leaves the base at-exit delisting row 100%
        bit-for-bit identical (zero row membership shift at as_of == last_traded_close_ts_ns);
        (c) every post-exit filing strictly < SEAL produces a separate clocked follow-up record!
        """
        filing_day = event_day + filing_lag
        norm_ivs = [
            (tk, vf, vt if (vf is None or vt is None or vt >= vf) else vf)
            for tk, vf, vt in intervals
        ]
        got = _resolve_entity_map_tickers_for_date(
            norm_ivs, event_day=event_day, filing_day=filing_day
        )
        expected = {
            tk
            for tk, vf, vt in norm_ivs
            if (vf is None or (event_day >= vf and filing_day >= vf))
            and (vt is None or event_day <= vt)
        }
        assert got == expected

        ns_day = 86_400 * 1_000_000_000
        lt_day = 18_500  # 2020-08-26 (well before 2024 seal)
        lt_close_ns = session_close_ts_ns(MarketId.US_EQ, lt_day)
        at_recs = [
            {
                "filing_day": lt_day + off,
                "effective_ts_ns": lt_close_ns + off * ns_day,
                "filing_avail_ts_ns": lt_close_ns + off * ns_day,
                "next_open_ts_ns": -1,
            }
            for off in at_exit_offsets
        ]
        post_recs = [
            {
                "filing_day": lt_day + off,
                "effective_ts_ns": lt_close_ns + off * ns_day,
                "filing_avail_ts_ns": lt_close_ns + off * ns_day,
                "next_open_ts_ns": -1,
            }
            for off in post_exit_offsets
        ]
        common_kw: dict[str, Any] = {
            "asset_uid": 123456,
            "legacy_asset_id": 7,
            "ticker": "TESTX",
            "first_traded_session_idx": 0,
            "first_traded_date": "2010-01-04",
            "last_traded_session_idx": 2500,
            "last_traded_date": "2020-08-26",
            "last_traded_day": lt_day,
            "last_traded_close_ts_ns": lt_close_ns,
            "n_traded_sessions": 2501,
            "last_traded_price_raw": 4.25,
            "exited_margin_20": True,
            "stale_close_fabricated_before": False,
            "stale_close_remaining_after_overlay": False,
            "fabricated_target_return_before": float("nan"),
            "interior_stale_transitions_before": 0,
            "interior_stale_remaining_after_overlay": 0,
            "mapped_exchange": "UNKNOWN",
        }
        base_only, fups_only, _, _ = build_causal_delisting_at_exit_and_followup_records(
            **common_kw, sec_rec={item_code: at_recs}
        )
        base_with_post, fups_with_post, _, _ = build_causal_delisting_at_exit_and_followup_records(
            **common_kw, sec_rec={item_code: [*at_recs, *post_recs]}
        )
        # Base at-exit snapshot MUST be 100% invariant to any future post-exit SEC filing!
        assert base_only["delist_evidence_matured_ts_ns"] == lt_close_ns
        assert base_with_post["delist_evidence_matured_ts_ns"] == lt_close_ns
        assert set(base_only.keys()) == set(base_with_post.keys())
        for k in base_only:
            v1, v2 = base_only[k], base_with_post[k]
            if isinstance(v1, float) and math.isnan(v1):
                assert isinstance(v2, float) and math.isnan(v2)
            else:
                assert v1 == v2, f"Post-exit filing mutated base at-exit column {k}: {v1} != {v2}"
        # Post-exit filings appear ONLY in separate explicitly clocked follow-up records!
        assert len(fups_only) == 0
        assert len(fups_with_post) == len(post_recs)
        for fr in fups_with_post:
            assert fr["followup_avail_ts_ns"] > lt_close_ns
            assert fr["followup_avail_ts_ns"] < SEAL_CUTOFF_TS_NS
            assert fr["followup_delay_days"] > 0.0

    @settings(derandomize=True, max_examples=40, deadline=None, database=None)
    @given(
        specs=st.lists(
            st.tuples(
                st.sampled_from(["us_fnspid", "us_sec_8k", "us_fomc", "us_gdelt"]),
                st.sampled_from(["TK0", "TK1", "TK2", "TK3", "TK4", "TK5", "TK6", None]),
                st.sampled_from(
                    [
                        "!",
                        "executive ids",
                        "tech stocks rally strongly today",
                        "tech stocks rally strongly today!",
                        "company files item 1.03 bankruptcy",
                        "fed holds policy rate steady",
                    ]
                ),
                st.integers(min_value=0, max_value=120_000),  # offset in seconds (~33h window)
                st.integers(min_value=0, max_value=3),  # accession bucket
                st.integers(min_value=0, max_value=999),  # raw row ordinal
            ),
            min_size=1,
            max_size=18,
        ),
        max_fanout=st.integers(min_value=2, max_value=5),
    )
    def test_prop_p1_22_fast_4band_simhash_exact_parity_with_reference(
        self,
        specs: list[tuple[str, str | None, str, int, int, int]],
        max_fanout: int,
    ) -> None:
        """P1-22 #5/#6 invariant: fast 4-band engine == canonical reference bit-for-bit."""
        base_ts = 1_680_000_000_000_000_000
        sec = 1_000_000_000
        events: list[CausalNewsEventV15] = []
        for i, (src, tk, hl, off_s, acc_b, row_ord) in enumerate(specs):
            is_mac = src in ("us_fomc", "us_gdelt") and tk is None
            is_fil = src == "us_sec_8k"
            raw_k = f"8k|{tk or 'MKT'}|0001-23-000{acc_b}|{row_ord}" if is_fil else None
            acc_id = (
                _extract_canonical_accession_id(src, raw_k, f"ev_{i}")
                if (is_fil or is_mac)
                else None
            )
            if is_fil and raw_k is not None:
                assert acc_id == f"8k|{tk or 'MKT'}|0001-23-000{acc_b}"
            events.append(
                CausalNewsEventV15(
                    source=src,
                    event_id=f"ev_{i}",
                    headline=hl,
                    pub_ts_ns=base_ts + off_s * sec,
                    market="US",
                    ticker=None if is_mac else tk,
                    accession_id=acc_id,
                    is_filing=is_fil,
                    is_macro=is_mac,
                    precision=TimestampPrecision.SECOND,
                )
            )
        ref = filter_and_quarantine_events_causal(
            events,
            seal_ts_ns=SEAL_CUTOFF_TS_NS,
            max_fanout_tickers=max_fanout,
            scraper_cap_per_ticker_24h=10,
        )
        fast_acc, fast_acct, _, _, fast_quar, fast_lineage = _run_fast_exact_v15_causal_filter(
            events,
            seal_ts_ns=SEAL_CUTOFF_TS_NS,
            max_fanout_tickers=max_fanout,
            scraper_cap_per_ticker_24h=10,
        )
        assert [e.event_id for e in fast_acc] == [e.event_id for e in ref.accepted_events]
        assert fast_quar == {e.event_id for e in ref.quarantined_events}
        assert fast_lineage == ref.dedup_lineage
        assert fast_acct == ref.accounting
        assert (
            fast_acct["n_primaries_kept"]
            + fast_acct["n_emitted_news"]
            + fast_acct["n_dedup_with_lineage"]
            + fast_acct["n_quarantined"]
            + fast_acct["n_rejected_causality"]
            == fast_acct["n_in"]
        )

    @settings(derandomize=True, max_examples=50, deadline=None, database=None)
    @given(
        mkt=st.sampled_from(["US", "CN", "CRYPTO"]),
        day_offset=st.integers(min_value=0, max_value=20),
        tz_hours=st.sampled_from([0, 8, -5]),
        out_of_day_shift_hours=st.sampled_from([-30, -25, 25, 30]),
    )
    def test_prop_p1_22_civil_date_t_plus_1_mixed_year_seal_and_tz_cutoffs(
        self,
        mkt: str,
        day_offset: int,
        tz_hours: int,
        out_of_day_shift_hours: int,
    ) -> None:
        """P1-18/P1-19 invariant: date-only midnight -> strict T+1, 0 post-seal carry, exact TZ."""
        base_d = dt.date(2023, 12, 10)
        grid_dates = [base_d + dt.timedelta(days=k) for k in range(30)]
        grid_epochs = np.array([(d - dt.date(1970, 1, 1)).days for d in grid_dates], dtype=np.int64)
        ev_date = base_d + dt.timedelta(days=day_offset)
        tz_src = dt.timezone(dt.timedelta(hours=tz_hours))
        dt_mid = dt.datetime(ev_date.year, ev_date.month, ev_date.day, 0, 0, 0, tzinfo=tz_src)
        midnight_ns = int(dt_mid.timestamp() * 1e9)
        ev = CausalNewsEventV15(
            source="cn_cninfo_disclosures" if mkt == "CN" else "us_sec_8k",
            event_id="date_only_ev",
            headline="quarterly earnings announcement beats guidance",
            pub_ts_ns=midnight_ns,
            market=mkt,
            ticker="AAA",
            asset_uid=1001,
            instrument_type=(
                "SINGLE_STOCK_CN"
                if mkt == "CN"
                else ("CRYPTO_SPOT" if mkt == "CRYPTO" else "SINGLE_STOCK_US")
            ),
            is_filing=True,
            precision=TimestampPrecision.DATE_ONLY_SHIFTED_T_PLUS_1,
        )
        if tz_hours == 0 or (mkt == "CN" and tz_hours == 8) or (mkt == "US" and tz_hours == -5):
            assert _infer_source_civil_date_iso(midnight_ns, mkt) == ev_date.isoformat()
            s_idx = _assign_v15_causal_session_preserving_civil_date(
                ev, session_epochs=grid_epochs, market=mkt
            )
            assert s_idx >= 0
            assert grid_dates[s_idx] > ev_date, "DATE_ONLY_SHIFTED_T_PLUS_1 must map strictly > D!"

        # Mixed-year CSR carry MUST NEVER emit any session >= 2024-01-01!
        csr = _build_v15_dual_mask_csr_from_events(
            [ev],
            session_epochs=grid_epochs,
            tickers=["AAA"],
            uid_by_legacy_id={0: 1001},
            market=mkt,
            instrument_types=[ev.instrument_type],
            seal_ts_ns=SEAL_CUTOFF_TS_NS,
        )
        if csr["session_idx"].size > 0:
            emitted_epochs = grid_epochs[csr["session_idx"]]
            assert int(emitted_epochs.max()) < PRE_2024_EPOCH_DAY

        # Out-of-civil-day custom cutoff MUST always fail closed with ValueError!
        bad_cutoffs = [
            int(
                (
                    dt.datetime(d.year, d.month, d.day, 12, 0, tzinfo=dt.UTC)
                    + dt.timedelta(hours=out_of_day_shift_hours)
                ).timestamp()
                * 1e9
            )
            for d in grid_dates[:3]
        ]
        with pytest.raises(ValueError, match="contradicts"):
            _build_v15_dual_mask_csr_from_events(
                [],
                session_epochs=grid_epochs[:3],
                tickers=["AAA"],
                uid_by_legacy_id={0: 1001},
                market=mkt,
                instrument_types=[ev.instrument_type],
                session_cutoff_ts_ns=bad_cutoffs,
                seal_ts_ns=SEAL_CUTOFF_TS_NS,
            )

    @settings(derandomize=True, max_examples=40, deadline=None, database=None)
    @given(
        seed=st.integers(min_value=0, max_value=10_000),
        n_rows=st.integers(min_value=40, max_value=80),
    )
    def test_prop_p1_22_item7_all_24ch_inactive_zero_masking(self, seed: int, n_rows: int) -> None:
        """Item #7 invariant: inactive ch00..17, ch18, ch19..23 ALWAYS scale to exact 0.0."""
        rng = np.random.default_rng(seed)
        raw = rng.normal(0.5, 1.5, size=(n_rows, 24)).astype(np.float32)
        mask = np.zeros((n_rows, 2), dtype=np.uint8)
        mask[:, 0] = rng.integers(0, 2, size=n_rows, dtype=np.uint8)
        mask[:, 1] = rng.integers(0, 2, size=n_rows, dtype=np.uint8)
        # Force a mix of active & inactive macro ch18 rows
        inactive_mac = rng.random(n_rows) < 0.5
        raw[inactive_mac, 18] = 0.0
        raw[mask[:, 0] == 0, :18] = 0.0
        raw[mask[:, 1] == 0, 19:] = 0.0

        scaler = fit_quantmind_v15_asinh_scaler(raw, mask, scale_min=0.05, clip_bound=8.0)
        z = scaler.transform(raw, mask)
        assert np.all(np.isfinite(z))
        assert np.all(np.abs(z) <= 8.0 + 1e-6)
        assert np.all(z[mask[:, 0] == 0, :18] == 0.0)
        assert np.all(z[np.abs(raw[:, 18]) <= 1e-6, 18] == 0.0)
        assert np.all(z[mask[:, 1] == 0, 19:] == 0.0)

    @settings(derandomize=True, max_examples=40, deadline=None, database=None)
    @given(
        rg_specs=st.lists(
            st.tuples(
                st.integers(min_value=1, max_value=50),  # num_rows
                st.booleans(),  # has_stats
                st.integers(min_value=18_262, max_value=19_720),  # lo_day
                st.integers(min_value=0, max_value=100),  # span
            ),
            min_size=1,
            max_size=5,
        ),
    )
    def test_prop_p2_1_partial_rg_stats_always_fail_closed(
        self,
        rg_specs: list[tuple[int, bool, int, int]],
    ) -> None:
        """P2-1 invariant: partial RG footer stats return (None, None); complete returns exact."""
        rgs = []
        all_ok = True
        exp_mins: list[str] = []
        exp_maxs: list[str] = []
        for nrows, has_s, lo_d, span in rg_specs:
            hi_d = min(lo_d + span, PRE_2024_EPOCH_DAY - 1)
            lo_iso = (dt.date(1970, 1, 1) + dt.timedelta(days=lo_d)).isoformat()
            hi_iso = (dt.date(1970, 1, 1) + dt.timedelta(days=hi_d)).isoformat()
            if has_s:
                st_obj = SimpleNamespace(
                    has_null_count=True, null_count=0, has_min_max=True, min=lo_iso, max=hi_iso
                )
                exp_mins.append(lo_iso)
                exp_maxs.append(hi_iso)
            else:
                all_ok = False
                st_obj = SimpleNamespace(has_null_count=True, null_count=0, has_min_max=False)
            rgs.append(
                SimpleNamespace(
                    num_rows=nrows,
                    column=lambda _idx, _s=st_obj: SimpleNamespace(statistics=_s),
                )
            )
        md = SimpleNamespace(num_row_groups=len(rgs), row_group=lambda i: rgs[i])
        got = _extract_col_footer_bounds(md, 0, "session_date")
        if all_ok:
            assert got == (min(exp_mins), max(exp_maxs))
        else:
            assert got == (None, None)

    @settings(derandomize=True, max_examples=30, deadline=None, database=None)
    @given(
        sizes=st.lists(st.integers(min_value=1, max_value=2048), min_size=1, max_size=6),
        man_size=st.integers(min_value=1, max_value=2048),
    )
    def test_prop_p2_2_overlay_subtotal_strictly_excludes_manifest(
        self,
        sizes: list[int],
        man_size: int,
    ) -> None:
        """P2-2 invariant: subtotal excluding manifest == sum(non-manifest) & enforces ceiling."""
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            for i, sz in enumerate(sizes):
                (d / f"art_{i}.bin").write_bytes(b"x" * sz)
            (d / "overlays_manifest_sha256.json").write_bytes(b"m" * man_size)
            cap = sum(sizes) + man_size + 100
            excl = _assert_overlay_disk_budget(d, cap, exclude_manifest=True)
            incl = _assert_overlay_disk_budget(d, cap, exclude_manifest=False)
            assert excl == sum(sizes)
            assert incl == sum(sizes) + man_size
            with pytest.raises(RuntimeError, match="exceeded budget"):
                _assert_overlay_disk_budget(d, sum(sizes), exclude_manifest=True)

    @settings(derandomize=True, max_examples=40, deadline=None, database=None)
    @given(
        exit_day=st.integers(min_value=PRE_2024_EPOCH_DAY - 15, max_value=PRE_2024_EPOCH_DAY - 1),
        lag_hours=st.integers(min_value=0, max_value=72),
        n_stk_macro=st.integers(min_value=1, max_value=4),
        uid_a=st.integers(min_value=1, max_value=10_000),
        uid_delta=st.integers(min_value=1, max_value=10_000),
    )
    def test_prop_pass3a_p0_1_close_vs_open_seal_and_p1_4_uid_macro_isolation(
        self,
        exit_day: int,
        lag_hours: int,
        n_stk_macro: int,
        uid_a: int,
        uid_delta: int,
    ) -> None:
        """P0-1 & P1-4 invariant: crypto close clock >= open + 24h & strict UID/macro isolation."""
        lag_ns = lag_hours * 3_600 * 1_000_000_000
        open_ts = session_open_ts_ns(MarketId.CRYPTO_24X7, exit_day)
        close_ts = session_close_ts_ns(MarketId.CRYPTO_24X7, exit_day)
        assert close_ts == open_ts + 86_400 * 1_000_000_000
        if exit_day == PRE_2024_EPOCH_DAY - 1:
            # 2023-12-31 open < SEAL, while 2023-12-31 daily close == SEAL (MUST be immature!)
            assert open_ts < SEAL_CUTOFF_TS_NS
            assert close_ts + lag_ns >= SEAL_CUTOFF_TS_NS

        # P1-4(a): Reused ticker with two distinct asset_uids NEVER suppresses second event!
        uid_b = uid_a + uid_delta
        base_ts = int(dt.datetime(2023, 12, 28, 14, 0, tzinfo=dt.UTC).timestamp() * 1e9)
        evs_dup = [
            CausalNewsEventV15(
                source="us_fnspid",
                event_id="u_a",
                headline="Recycled ticker reports major operational update",
                pub_ts_ns=base_ts,
                market="US",
                ticker="REUSE",
                instrument_type="SINGLE_STOCK_US",
                asset_uid=uid_a,
                precision=TimestampPrecision.SECOND,
            ),
            CausalNewsEventV15(
                source="us_fnspid",
                event_id="u_b",
                headline="Recycled ticker reports major operational update",
                pub_ts_ns=base_ts + 1_000_000_000,
                market="US",
                ticker="REUSE",
                instrument_type="SINGLE_STOCK_US",
                asset_uid=uid_b,
                precision=TimestampPrecision.SECOND,
            ),
        ]
        acc, acct, _, _, _, _ = _run_fast_exact_v15_causal_filter(
            evs_dup, seal_ts_ns=SEAL_CUTOFF_TS_NS
        )
        assert len(acc) == 2
        assert acct["n_dedup_with_lineage"] == 0

        # P1-4(b): SINGLE_STOCK_US macro events NEVER leak into INDEX_ETF_HEDGE rows!
        d28 = (dt.date(2023, 12, 28) - dt.date(1970, 1, 1)).days
        se = np.array([d28, d28 + 1], dtype=np.int64)
        mix_evs = [
            CausalNewsEventV15(
                source="us_news_benzinga",
                event_id="s_ev",
                headline="Stock firm beats earnings",
                pub_ts_ns=base_ts,
                market="US",
                ticker="STK",
                instrument_type="SINGLE_STOCK_US",
                asset_uid=uid_a,
                precision=TimestampPrecision.SECOND,
            ),
            CausalNewsEventV15(
                source="us_news_benzinga",
                event_id="e_ev",
                headline="Index fund rebalances portfolio",
                pub_ts_ns=base_ts,
                market="US",
                ticker="ETF",
                instrument_type="INDEX_ETF_HEDGE",
                asset_uid=uid_b,
                precision=TimestampPrecision.SECOND,
            ),
            *[
                CausalNewsEventV15(
                    source="us_fomc",
                    event_id=f"m_{k}",
                    headline=f"Federal Reserve statement {k}",
                    pub_ts_ns=base_ts + (k + 1) * 1_000_000_000,
                    market="US",
                    ticker=None,
                    instrument_type="SINGLE_STOCK_US",
                    is_macro=True,
                    precision=TimestampPrecision.SECOND,
                )
                for k in range(n_stk_macro)
            ],
        ]
        csr = _build_v15_dual_mask_csr_from_events(
            mix_evs,
            session_epochs=se,
            tickers=["STK", "ETF"],
            uid_by_legacy_id={0: uid_a, 1: uid_b},
            market="US",
            instrument_types=["SINGLE_STOCK_US", "INDEX_ETF_HEDGE"],
            seal_ts_ns=SEAL_CUTOFF_TS_NS,
        )
        ev_m = csr["mask"][:, 0] == 1
        stk_v18 = float(csr["features"][ev_m & (csr["asset_uids"] == uid_a)][0, 18])
        etf_v18 = float(csr["features"][ev_m & (csr["asset_uids"] == uid_b)][0, 18])
        assert math.isclose(stk_v18, math.asinh(math.log1p(float(n_stk_macro))), abs_tol=1e-5)
        assert etf_v18 == 0.0

    @settings(derandomize=True, max_examples=40, deadline=None, database=None)
    @given(
        hl_a=st.text(alphabet="abcdefghijklmnopqrstuvwxyz ", min_size=5, max_size=24),
        hl_b=st.text(alphabet="abcdefghijklmnopqrstuvwxyz ", min_size=5, max_size=24),
        null_tok=st.sampled_from(["None", "none", "NaN", "null", ""]),
        ord_a=st.integers(min_value=0, max_value=9999),
        ord_b=st.integers(min_value=0, max_value=9999),
        bad_overlap=st.integers(min_value=1, max_value=50),
        overlap_field=st.sampled_from(
            [
                "n_val_sessions_in_scaler_fit",
                "n_cal_sessions_in_scaler_fit",
                "n_eval_sessions_in_scaler_fit",
            ]
        ),
    )
    def test_prop_pass3a_p0_2_mask_sha_binding_p1_5_null_acc_and_p1_6_fail_closed(
        self,
        hl_a: str,
        hl_b: str,
        null_tok: str,
        ord_a: int,
        ord_b: int,
        bad_overlap: int,
        overlap_field: str,
    ) -> None:
        """P0-2/P1-5/P1-6 invariant: null SEC acc hashes content; CLI gates always fail closed."""
        ts = 1_680_000_000_000_000_000
        ka = _extract_canonical_accession_id(
            "us_sec_8k", f"8k|XYZ|{null_tok}|{ord_a}", f"ea_{ord_a}", pub_ts_ns=ts, headline=hl_a
        )
        kb = _extract_canonical_accession_id(
            "us_sec_8k", f"8k|XYZ|{null_tok}|{ord_b}", f"eb_{ord_b}", pub_ts_ns=ts, headline=hl_b
        )
        assert ka.startswith("8k|XYZ|sha256:")
        assert kb.startswith("8k|XYZ|sha256:")
        norm_a = " ".join(hl_a.lower().split())
        norm_b = " ".join(hl_b.lower().split())
        if norm_a == norm_b:
            assert ka == kb
        else:
            assert ka != kb

        scripts_dir = str(REPO_ROOT / "scripts")
        if scripts_dir not in sys.path:
            sys.path.insert(0, scripts_dir)
        from v15_full_dataset_census_and_overlay import evaluate_domain3_certification_gates

        # Minimal valid synthetic gate payload (Pass 5A-FDA strict metrics & digest consistency!)
        valid_sha = "a" * 64
        us_csr_sha = "c" * 64
        cn_csr_sha = "d" * 64
        ch_names = [f"ch_{i:02d}" for i in range(24)]
        by_era_syn = {
            ek: {
                "era_low_support_fallback_rate": 0.0,
                "channels": {
                    cn_i: {
                        "channel_group": "dense_core" if idx < 10 else "sparse_subtype",
                        "active_rows": 100,
                        "sat_rate_active": 0.0,
                        "iqr_z_active_fit_support": 0.50 if idx >= 1 else 0.10,
                        "spearman_raw_vs_z_active": 0.99,
                        "mad_z_active": 0.25,
                        "preserves_signal_vs_const_control": True,
                        "strict_channel_passed": idx >= 1,  # 1 dense_core fail per era (6 total)
                    }
                    for idx, cn_i in enumerate(ch_names)
                },
            }
            for ek in ("2000_2009", "2010_2017", "2018_2023")
        }

        def _mk_qm(csr_sha: str, *, include_us_etf: bool) -> dict[str, Any]:
            rb_rec: dict[str, Any] = {
                "rows": 100,
                "sha256": csr_sha,
                "readback_verified_sha256": csr_sha,
                "readback_n_event_day_double_bit_rows": 40,
                "readback_n_carry_only_rows": 60,
                "readback_ch0_17_raw_carry_only_violations": 0,
                "readback_ch0_17_z_carry_only_violations": 0,
                "readback_ch18_inactive_z_violations": 0,
                "readback_ch19_23_raw_inactive_violations": 0,
                "readback_ch19_23_inactive_z_violations": 0,
                "readback_all_24ch_inactive_z_violations": 0,
                "readback_n_invalid_mask_domain_rows": 0,
                "readback_n_nonfinite_csr_rows": 0,
                "readback_n_z_out_of_clip_bound_rows": 0,
            }
            if include_us_etf:
                rb_rec["readback_n_us_etf_rows"] = 10
                rb_rec["readback_n_us_etf_stock_macro_ch18_nonzero"] = 0
            return {
                "v15_dual_mask_csr_gate_qm3": {
                    "n_val_sessions_in_scaler_fit": 0,
                    "n_cal_sessions_in_scaler_fit": 0,
                    "n_eval_sessions_in_scaler_fit": 0,
                    "by_era": copy.deepcopy(by_era_syn),
                    "persisted_dual_mask_csr_receipt": rb_rec,
                }
            }

        h1y_ph = {
            p: {
                "strictly_pre_2024": True,
                "accounting_conserved": True,
                "n_eligible_survivor_matured": 100,
                "n_delisted_dlret_tier1_observed": 0,
                "n_delisted_dlret_tier2_imputed_matured": 0,
                "max_realized_label_avail_ts_ns": SEAL_CUTOFF_TS_NS - 86_400 * 1_000_000_000,
            }
            for p in ("train", "val", "cal", "eval")
        }
        em_phys = {
            k: {
                "present": True,
                "rows": 100,
                "n_seal_violations": 0,
                "n_surviving_forbidden_columns": 0,
                "n_notice_date_ordering_violations": 0,
            }
            for k in ("dividends", "buybacks", "buybacks_outcome", "share_capital")
        }
        base_payload: dict[str, Any] = {
            "v14_census": {
                "totals": {
                    "all_172_chunks_audited": True,
                    "store_nan_count": 0,
                    "store_inf_count": 0,
                }
            },
            "uid_audit": {
                "n_global_v15_uid_collisions": 0,
                "cross_producer_merge_parity": {"byte_for_byte_match": True},
            },
            "delist_audit": {
                "reader_verified_mask_sha256": valid_sha,
                "reader_roundtrip_verified_from_persisted_parquet": True,
                "n_unrecognized_or_inactive_mask_rows": 0,
                "us_modern": {
                    "reader_roundtrip_verified": True,
                    "reader_verified_mask_sha256": valid_sha,
                    "n_stale_fabricated_margin_after": 0,
                    "n_pure_interior_stale_transitions_after": 0,
                    "n_mask_uid_mismatches": 0,
                    "n_excess_quarantine_cells": 0,
                    "n_base_rows_shifted_by_post_exit_filing": 0,
                    "n_rows_post_exit_flag_leaked_at_exit": 0,
                },
                "cn_modern_summary": {"n_excess_quarantine_cells": 0},
                "crypto_modern_summary": {"n_excess_quarantine_cells": 0},
            },
            "h1y_calendars": {
                "all_calendars_120_120_252_verified": True,
                "per_asset_h1y_maturity": {
                    m: {
                        "phases": copy.deepcopy(h1y_ph),
                        "eval_asset_settlement_traces": [
                            {
                                "label_avail_ts_ns": SEAL_CUTOFF_TS_NS - 86_400 * 1_000_000_000,
                                "price_exit": 100.0,
                            }
                        ],
                    }
                    for m in ("US_2000", "CN_2000", "CRYPTO_PRE2024")
                },
            },
            "eastmoney_audit": {
                "total_surviving_forbidden_columns": 0,
                "total_notice_date_ordering_violations": 0,
                "all_required_sanitized_tables_present": True,
                "missing_required_sanitized_tables": [],
                "materialized_sanitized_parquets": copy.deepcopy(em_phys),
            },
            "quantmind_audit": {
                "US": _mk_qm(us_csr_sha, include_us_etf=True),
                "CN": _mk_qm(cn_csr_sha, include_us_etf=False),
                "combined_strict_gate_qm3_verdict": {
                    "strict_all_144_market_era_channel_cells_passed": False,
                    "dense_core_60_market_era_channel_cells_passed": False,
                    "n_cells_total": 144,
                    "n_cells_passed": 138,
                    "n_cells_failed": 6,
                    "n_dense_core_failures": 6,
                },
            },
            "mode_a_inventory": {"totals": {"n_unverified_bound_parquets": 0}},
            "mode_b_inventory": {"mixed_into_mode_a": False},
            "written_files": {
                "stale_close_quarantine_mask.parquet": {"sha256": valid_sha},
                "quantmind_v15_dual_mask_csr_US.parquet": {"sha256": us_csr_sha},
                "quantmind_v15_dual_mask_csr_CN.parquet": {"sha256": cn_csr_sha},
            },
        }
        assert (
            evaluate_domain3_certification_gates(base_payload)["overall_certification_status"]
            == "CONDITIONAL_STRICT_GATE_QM3_FAIL"
        )
        # Any nonzero val/cal/eval overlap MUST fail closed!
        mut_ov = copy.deepcopy(base_payload)
        mut_ov["quantmind_audit"]["US"]["v15_dual_mask_csr_gate_qm3"][overlap_field] = bad_overlap
        assert (
            evaluate_domain3_certification_gates(mut_ov)["overall_certification_status"] == "FAIL"
        )
        # Any mask SHA-256 mismatch MUST fail closed!
        mut_sha = copy.deepcopy(base_payload)
        mut_sha["written_files"]["stale_close_quarantine_mask.parquet"]["sha256"] = "b" * 64
        assert (
            evaluate_domain3_certification_gates(mut_sha)["overall_certification_status"] == "FAIL"
        )

    @settings(derandomize=True, max_examples=24, deadline=None, database=None)
    @given(
        n_assets=st.integers(min_value=3, max_value=12),
        exit_px_scale=st.floats(min_value=0.01, max_value=5000.0, allow_nan=False),
        flip_exit_validity=st.booleans(),
        seed=st.integers(min_value=0, max_value=10_000),
    )
    def test_prop_pass4a_p0_1_h1y_trace_serializer_redacts_post_seal_and_ignores_exit_validity(
        self,
        n_assets: int,
        exit_px_scale: float,
        flip_exit_validity: bool,
        seed: int,
    ) -> None:
        """P0-1 & P2-4 property: real _build_h1y_eval_settlement_traces never leaks post-seal px."""
        rng = np.random.default_rng(seed)
        # Last session is 2023-12-31 (CRYPTO close == 2024-01-01T00:00Z == SEAL_CUTOFF_TS_NS!)
        t_len = 8
        shift = 2
        s_days = np.arange(PRE_2024_EPOCH_DAY - t_len, PRE_2024_EPOCH_DAY, dtype=np.int64)
        present = rng.random((t_len, n_assets)) > 0.25
        present[0, :2] = True
        present[1, :2] = True
        present[5, :2] = True
        present[6, :2] = True
        valid_px = present.copy()
        tickers = [f"COIN{i}USDT" for i in range(n_assets)]
        uid_map = {i: 0x5000 + i for i in range(n_assets)}
        trace_px = {
            1: {i: float(exit_px_scale * (i + 1)) for i in range(n_assets)},
            2: {i: float(exit_px_scale * (i + 2)) for i in range(n_assets)},
            6: {i: float(exit_px_scale * (i + 3)) for i in range(n_assets)},
            # Deliberately place tempting prices at post-seal session 7 (2023-12-31)!
            7: {i: float(exit_px_scale * (i + 4)) for i in range(n_assets)},
        }
        traces_a = _build_h1y_eval_settlement_traces(
            present=present,
            valid_px=valid_px,
            s_days=s_days,
            tickers=tickers,
            eval_start=0,
            eval_end=5,
            shift=shift,
            mkt_enum=MarketId.CRYPTO_24X7,
            price_field_clock=ExecutionClock.CLOSE_TO_CLOSE_LEGACY,
            settlement_lag_ns=0,
            trace_px_by_sess=trace_px,
            uid_by_legacy_id=uid_map,
        )
        valid_px_b = valid_px.copy()
        if flip_exit_validity:
            valid_px_b[7, :] = ~valid_px_b[7, :]
        else:
            valid_px_b[7, :] = False
        traces_b = _build_h1y_eval_settlement_traces(
            present=present,
            valid_px=valid_px_b,
            s_days=s_days,
            tickers=tickers,
            eval_start=0,
            eval_end=5,
            shift=shift,
            mkt_enum=MarketId.CRYPTO_24X7,
            price_field_clock=ExecutionClock.CLOSE_TO_CLOSE_LEGACY,
            settlement_lag_ns=0,
            trace_px_by_sess=trace_px,
            uid_by_legacy_id=uid_map,
        )
        imm_a = [tr for tr in traces_a if tr["classification"] == "immature_post_seal"]
        imm_b = [tr for tr in traces_b if tr["classification"] == "immature_post_seal"]
        assert len(imm_a) >= 2
        # Witness UID selection MUST be 100% invariant to valid_px[ex_last_ev]!
        assert [tr["legacy_asset_id"] for tr in imm_a] == [tr["legacy_asset_id"] for tr in imm_b]
        for tr in imm_a:
            assert int(tr["label_avail_ts_ns"]) == SEAL_CUTOFF_TS_NS
            assert tr["price_exit"] is None
            assert tr["exit_price_redacted_post_seal"] is True

    @settings(derandomize=True, max_examples=16, deadline=None, database=None)
    @given(
        payload_len=st.integers(min_value=16, max_value=256),
        flip_pos=st.integers(min_value=0, max_value=255),
        target_kind=st.sampled_from(["mask", "us_csr", "cn_csr"]),
    )
    def test_prop_pass4a_p0_2_publication_digest_verifier_rejects_same_size_byte_swap(
        self,
        payload_len: int,
        flip_pos: int,
        target_kind: str,
    ) -> None:
        """P0-2 & P2-4 property: real publication digest verifier catches ANY same-size 1B swap."""
        with tempfile.TemporaryDirectory() as td:
            ov = Path(td)
            pos = flip_pos % payload_len
            files_map = {
                "mask": "stale_close_quarantine_mask.parquet",
                "us_csr": "quantmind_v15_dual_mask_csr_US.parquet",
                "cn_csr": "quantmind_v15_dual_mask_csr_CN.parquet",
            }
            written: dict[str, dict[str, Any]] = {}
            for tag, fname in files_map.items():
                raw = bytes(((i * 31 + len(tag)) & 0xFF) for i in range(payload_len))
                p = ov / fname
                p.write_bytes(raw)
                written[fname] = {"path": str(p), "bytes": len(raw), "sha256": _sha256_file(p)}

            delist_a = {
                "reader_verified_mask_sha256": written["stale_close_quarantine_mask.parquet"][
                    "sha256"
                ]
            }
            qm_a = {
                "US": {
                    "v15_dual_mask_csr_gate_qm3": {
                        "persisted_dual_mask_csr_receipt": {
                            "readback_verified_sha256": written[
                                "quantmind_v15_dual_mask_csr_US.parquet"
                            ]["sha256"],
                        }
                    }
                },
                "CN": {
                    "v15_dual_mask_csr_gate_qm3": {
                        "persisted_dual_mask_csr_receipt": {
                            "readback_verified_sha256": written[
                                "quantmind_v15_dual_mask_csr_CN.parquet"
                            ]["sha256"],
                        }
                    }
                },
            }
            # Clean directory passes publication verification
            _verify_published_overlay_digests_on_disk(
                ov, written, delist_audit=delist_a, qm_audit=qm_a
            )
            # Flip 1 byte in place (EXACT same file byte size!) -> MUST raise RuntimeError!
            mut_p = ov / files_map[target_kind]
            b_arr = bytearray(mut_p.read_bytes())
            b_arr[pos] ^= 0xFF
            mut_p.write_bytes(bytes(b_arr))
            assert mut_p.stat().st_size == payload_len
            with pytest.raises(RuntimeError, match="digest mismatch"):
                _verify_published_overlay_digests_on_disk(
                    ov, written, delist_audit=delist_a, qm_audit=qm_a
                )

    @settings(derandomize=True, max_examples=30, deadline=None, database=None)
    @given(
        t_len=st.integers(min_value=14, max_value=32),
        margin=st.integers(min_value=2, max_value=6),
        tau_frac=st.floats(min_value=0.25, max_value=0.75),
        seed=st.integers(min_value=0, max_value=10_000),
    )
    def test_prop_pass4a_p1_1_two_tape_causal_delisting_episode_invariance(
        self,
        t_len: int,
        margin: int,
        tau_frac: float,
        seed: int,
    ) -> None:
        """P1-1 property: two tapes identical through tau yield 100% identical episodes <= tau."""
        rng = np.random.default_rng(seed)
        n_assets = 6
        tau_idx = max(margin, min(t_len - 2, int(t_len * tau_frac)))
        tape_1 = rng.random((t_len, n_assets)) > 0.55
        tape_2 = tape_1.copy()
        # Diverge arbitrarily after tau_idx (assets may resume trading, halt, or stay silent!)
        tape_2[tau_idx + 1 :, :] = rng.random((t_len - tau_idx - 1, n_assets)) > 0.50

        eps_1 = [
            ep
            for ep in _extract_causal_margin_non_trading_episodes(tape_1, margin_sessions=margin)
            if ep[2] <= tau_idx
        ]
        eps_2 = [
            ep
            for ep in _extract_causal_margin_non_trading_episodes(tape_2, margin_sessions=margin)
            if ep[2] <= tau_idx
        ]
        assert eps_1 == eps_2, (
            f"P1-1 causality violation: episodes confirmed <= {tau_idx} differed across tapes!"
        )
        for _aid, lt, ct in eps_1:
            assert ct == lt + margin
            assert bool(tape_1[lt, _aid]) is True
            assert not bool(tape_1[lt + 1 : ct + 1, _aid].any())

    @settings(derandomize=True, max_examples=24, deadline=None, database=None)
    @given(
        year=st.integers(min_value=1970, max_value=2030),
        day_of_year=st.integers(min_value=0, max_value=364),
        sec_of_day=st.integers(min_value=0, max_value=86_399),
        micro=st.integers(min_value=0, max_value=999_999),
    )
    def test_prop_pass5a_p2_2_to_utc_ns_zero_fp64_rounding_error(
        self,
        year: int,
        day_of_year: int,
        sec_of_day: int,
        micro: int,
    ) -> None:
        """Pass 5A-FDA P2-2 property: _to_utc_ns has EXACT 0 ns error on all dt.datetime inputs."""
        base_d = dt.datetime(year, 1, 1, tzinfo=dt.UTC) + dt.timedelta(
            days=day_of_year, seconds=sec_of_day, microseconds=micro
        )
        got = _to_utc_ns(base_d)
        expected = int(pd.Timestamp(base_d).value)
        assert got == expected

    @settings(derandomize=True, max_examples=20, deadline=None, database=None)
    @given(
        mut_field=st.sampled_from(
            [
                "asset_uid_hex",
                "legacy_asset_id",
                "ticker",
                "last_traded_date",
                "last_traded_close_ts_ns",
                "exit_confirmed_session_idx",
                "exit_confirmation_ts_ns",
                "sec_effective_ts_ns",
                "followup_delay_days",
                "cumulative_has_sec_8k_103",
                "cumulative_has_sec_8k_301",
                "cumulative_has_sec_8k_201",
                "revised_effective_exchange_tier",
                "revised_dlret_tier",
                "revised_dlret_tier_name",
                "revised_dlret_calibrated_prior",
                "revised_p_ruin_prior",
            ]
        ),
    )
    def test_prop_pass5a_p1_6_followup_all_17_non_key_columns_immutable(
        self,
        mut_field: str,
    ) -> None:
        """Pass 5A-FDA P1-6 property: mutating ANY of the 17 non-key columns raises RuntimeError."""
        with tempfile.TemporaryDirectory() as td:
            fup_p = Path(td) / "followups.parquet"
            d_lt = (dt.date(2020, 3, 10) - dt.date(1970, 1, 1)).days
            lt_ns = session_close_ts_ns(MarketId.US_EQ, d_lt)
            ct_ns = session_close_ts_ns(MarketId.US_EQ, d_lt + 28)
            f1_ns = ct_ns + 5 * 86_400 * 1_000_000_000
            rec_f1 = {
                "filing_day": d_lt + 33,
                "filing_avail_ts_ns": f1_ns,
                "effective_ts_ns": f1_ns,
            }
            _, fups, _, _ = build_causal_delisting_at_exit_and_followup_records(
                asset_uid=2002,
                legacy_asset_id=7,
                ticker="IMMUTX",
                first_traded_session_idx=0,
                first_traded_date="2010-01-04",
                last_traded_session_idx=100,
                last_traded_date="2020-03-10",
                last_traded_day=d_lt,
                last_traded_close_ts_ns=lt_ns,
                exit_confirmed_session_idx=120,
                exit_confirmed_date="2020-04-07",
                exit_confirmation_ts_ns=ct_ns,
                n_traded_sessions=101,
                last_traded_price_raw=5.0,
                exited_margin_20=True,
                stale_close_fabricated_before=True,
                stale_close_remaining_after_overlay=False,
                fabricated_target_return_before=0.0,
                interior_stale_transitions_before=0,
                interior_stale_remaining_after_overlay=0,
                mapped_exchange="UNKNOWN",
                sec_rec={"3.01": [rec_f1]},
            )
            _append_only_persist_delisting_followups(fup_p, fups)
            mut = copy.deepcopy(fups)
            orig = mut[0][mut_field]
            if isinstance(orig, bool):
                mut[0][mut_field] = not orig
            elif isinstance(orig, int):
                mut[0][mut_field] = orig + 1
            elif isinstance(orig, float):
                mut[0][mut_field] = (
                    0.123456 if (math.isnan(orig) or abs(orig) < 1e-6) else orig + 0.5
                )
            else:
                mut[0][mut_field] = f"{orig}_TAMPERED"
            with pytest.raises(RuntimeError, match="Append-only follow-up immutability violation"):
                _append_only_persist_delisting_followups(fup_p, mut)


def test_pass4a_fda_all_p0_p1_p2_surgical_closures(tmp_path: Path) -> None:
    """Comprehensive targeted witnesses for ALL Pass 4A-FDA P0/P1/P2 closures."""
    scripts_dir = str(REPO_ROOT / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    from v15_full_dataset_census_and_overlay import (
        evaluate_domain3_certification_gates,
        render_full_dataset_audit_markdown,
    )

    # 1. P0-2: Deleting reader_verified_mask_sha256 MUST fail closed (NEVER substitute writer!)
    manifest = _load_json("overlays_manifest_sha256.json")
    clean_res = {
        "elapsed_seconds": 1.0,
        "overlay_root": str(DEFAULT_OVERLAY_ROOT),
        "total_overlay_bytes": int(manifest["total_overlay_bytes_excluding_manifest"]),
        "total_overlay_mib": round(
            int(manifest["total_overlay_bytes_excluding_manifest"]) / (1024 * 1024), 3
        ),
        "v14_census": _load_json("v14_complete_172_chunk_census.json"),
        "uid_audit": _load_json("asset_uid_master_map_audit.json"),
        "delist_audit": _load_json("delisting_quarantine_audit.json"),
        "h1y_calendars": _load_json("shifted_h1y_calendars.json"),
        "eastmoney_audit": _load_json("eastmoney_clean_schema_audit.json"),
        "quantmind_audit": _load_json("quantmind_antiflood_overlay_audit.json"),
        "mode_a_inventory": _load_json("full_disk_mode_a_inventory.json"),
        "mode_b_inventory": _load_json("modeB_inventory_only.json"),
        "written_files": copy.deepcopy(manifest["files"]),
    }
    no_reader_sha = copy.deepcopy(clean_res)
    del no_reader_sha["delist_audit"]["reader_verified_mask_sha256"]
    assert "sha256" in no_reader_sha["delist_audit"]["mask_file_receipt"]
    g_nors = evaluate_domain3_certification_gates(no_reader_sha)
    assert g_nors["gate_stale_close_mask_sha256_bound"] is False
    assert g_nors["gate_stale_close_reader_passed"] is False
    assert g_nors["overall_certification_status"] == "FAIL"

    # 2. P1-6: Changing ONLY CN CSR digest OR flipping combined strict flag -> hard FAIL!
    bad_cn_csr = copy.deepcopy(clean_res)
    bad_cn_csr["written_files"]["quantmind_v15_dual_mask_csr_CN.parquet"]["sha256"] = "f" * 64
    g_csr = evaluate_domain3_certification_gates(bad_cn_csr)
    assert g_csr["gate_quantmind_24ch_mask_readback_passed"] is False
    assert g_csr["overall_certification_status"] == "FAIL"

    contra_qm3 = copy.deepcopy(clean_res)
    contra_qm3["quantmind_audit"]["combined_strict_gate_qm3_verdict"][
        "strict_all_144_market_era_channel_cells_passed"
    ] = True
    g_contra = evaluate_domain3_certification_gates(contra_qm3)
    assert g_contra["gate_qm3_verdict_consistent_with_cells_passed"] is False
    assert g_contra["gate_qm3_strict_all_144_cells_passed"] is False
    assert g_contra["overall_certification_status"] == "FAIL"

    # 3. P1-1: Append-only follow-up ledger preserves prior records & rejects silent mutation!
    fup_p = tmp_path / "followups.parquet"
    d_lt = (dt.date(2020, 3, 10) - dt.date(1970, 1, 1)).days
    lt_ns = session_close_ts_ns(MarketId.US_EQ, d_lt)
    ct_ns = session_close_ts_ns(MarketId.US_EQ, d_lt + 28)
    f1_ns = ct_ns + 5 * 86_400 * 1_000_000_000
    f2_ns = ct_ns + 15 * 86_400 * 1_000_000_000
    rec_f1 = {"filing_day": d_lt + 33, "filing_avail_ts_ns": f1_ns, "effective_ts_ns": f1_ns}
    rec_f2 = {"filing_day": d_lt + 43, "filing_avail_ts_ns": f2_ns, "effective_ts_ns": f2_ns}
    _, fups_1, _, _ = build_causal_delisting_at_exit_and_followup_records(
        asset_uid=1001,
        legacy_asset_id=5,
        ticker="TESTX",
        first_traded_session_idx=0,
        first_traded_date="2010-01-04",
        last_traded_session_idx=100,
        last_traded_date="2020-03-10",
        last_traded_day=d_lt,
        last_traded_close_ts_ns=lt_ns,
        exit_confirmed_session_idx=120,
        exit_confirmed_date="2020-04-07",
        exit_confirmation_ts_ns=ct_ns,
        n_traded_sessions=101,
        last_traded_price_raw=5.0,
        exited_margin_20=True,
        stale_close_fabricated_before=True,
        stale_close_remaining_after_overlay=False,
        fabricated_target_return_before=0.0,
        interior_stale_transitions_before=0,
        interior_stale_remaining_after_overlay=0,
        mapped_exchange="UNKNOWN",
        sec_rec={"3.01": [rec_f1]},
    )
    _, meta1, rows1 = _append_only_persist_delisting_followups(fup_p, fups_1)
    assert len(rows1) == 1 and meta1["n_newly_appended_records"] == 1
    # Appending a second later filing preserves the first record monotonically
    _, fups_2, _, _ = build_causal_delisting_at_exit_and_followup_records(
        asset_uid=1001,
        legacy_asset_id=5,
        ticker="TESTX",
        first_traded_session_idx=0,
        first_traded_date="2010-01-04",
        last_traded_session_idx=100,
        last_traded_date="2020-03-10",
        last_traded_day=d_lt,
        last_traded_close_ts_ns=lt_ns,
        exit_confirmed_session_idx=120,
        exit_confirmed_date="2020-04-07",
        exit_confirmation_ts_ns=ct_ns,
        n_traded_sessions=101,
        last_traded_price_raw=5.0,
        exited_margin_20=True,
        stale_close_fabricated_before=True,
        stale_close_remaining_after_overlay=False,
        fabricated_target_return_before=0.0,
        interior_stale_transitions_before=0,
        interior_stale_remaining_after_overlay=0,
        mapped_exchange="UNKNOWN",
        sec_rec={"3.01": [rec_f1], "1.03": [rec_f2]},
    )
    _, meta2, rows2 = _append_only_persist_delisting_followups(fup_p, fups_2)
    assert len(rows2) == 2
    assert meta2["n_preserved_prior_records"] == 1
    assert meta2["n_newly_appended_records"] == 1
    # Attempting to silently mutate a prior published record MUST raise RuntimeError!
    mut_fup = copy.deepcopy(fups_1)
    mut_fup[0]["revised_p_ruin_prior"] = 0.99
    with pytest.raises(RuntimeError, match="Append-only follow-up immutability violation"):
        _append_only_persist_delisting_followups(fup_p, mut_fup)

    # 4. P1-2: Out-of-universe entity_map OLD interval blocks static EDGAR (None, None) fallback!
    sec_d = tmp_path / "sec_p1_2"
    edg_d = tmp_path / "edgar_p1_2"
    sec_d.mkdir(parents=True)
    edg_d.mkdir(parents=True)
    pq.write_table(
        pa.table(
            {
                "cik": ["0000099999"],
                "ticker": ["OLD_OUT_OF_UNIV"],
                "valid_from": [dt.date(2000, 1, 1)],
                "valid_to": [dt.date(2015, 12, 31)],
            }
        ),
        sec_d / "entity_map.parquet",
    )
    pq.write_table(
        pa.table({"cik": ["0000099999", "0000088888"], "tickers": ["NEW_IN_UNIV", "FALLB"]}),
        edg_d / "cik_ticker_map.parquet",
    )
    t_2010 = dt.datetime(2010, 6, 1, 14, 0, tzinfo=dt.UTC)
    pq.write_table(
        pa.table(
            {
                "cik": ["0000099999", "0000088888"],
                "form": ["8-K", "8-K"],
                "accession_no": ["acc-old-1", "acc-fb-1"],
                "accepted_at": [t_2010, t_2010],
                "knowledge_date": [t_2010, t_2010],
                "filing_date": [dt.date(2010, 6, 1), dt.date(2010, 6, 1)],
                "report_date": [dt.date(2010, 6, 1), dt.date(2010, 6, 1)],
                "items_raw": ["2.02", "2.02"],
                "primary_document_description": ["Old filing", "Fallback filing"],
            }
        ),
        sec_d / "filings.parquet",
    )
    evs_p12, st_p12 = _load_us_sec_8k_causal_v15(
        sec_d, tickers=["NEW_IN_UNIV", "FALLB"], edgar_dir=edg_d
    )
    assert [e.ticker for e in evs_p12] == ["FALLB"]
    assert st_p12["ciks_blocked_from_unbounded_fallback"] == 1
    assert st_p12["ciks_from_unbounded_edgar_fallback"] == 1
    assert st_p12["n_filings_from_unbounded_edgar_fallback"] == 1

    # 5. P1-3: Disk adapter multi-slot reused ticker resolves by epoch & fails closed if ambiguous!
    d2005 = (dt.date(2005, 1, 1) - dt.date(1970, 1, 1)).days
    d2010 = (dt.date(2010, 12, 31) - dt.date(1970, 1, 1)).days
    d2015 = (dt.date(2015, 1, 1) - dt.date(1970, 1, 1)).days
    d2022 = (dt.date(2022, 12, 31) - dt.date(1970, 1, 1)).days
    s_idx = _build_disk_ticker_slot_index(
        ["XYZ", "XYZ"],
        {0: 9001, 1: 9002},
        instrument_types=["SINGLE_STOCK_US", "SINGLE_STOCK_US"],
        lifespan_days_by_legacy_id={0: (d2005, d2010), 1: (d2015, d2022)},
    )
    sl0, u0, _, amb0 = _resolve_disk_event_slot_uid_and_itype(
        "XYZ", d2005 + 100, s_idx, "SINGLE_STOCK_US"
    )
    sl1, u1, _, amb1 = _resolve_disk_event_slot_uid_and_itype(
        "XYZ", d2015 + 100, s_idx, "SINGLE_STOCK_US"
    )
    sl_amb, u_amb, _, amb_gap = _resolve_disk_event_slot_uid_and_itype(
        "XYZ", d2010 + 200, s_idx, "SINGLE_STOCK_US"
    )
    assert (sl0, u0, amb0) == (0, 9001, False)
    assert (sl1, u1, amb1) == (1, 9002, False)
    assert (sl_amb, u_amb, amb_gap) == (None, None, True)

    # 6. P1-4: Real US ETF catalog classifies 4,341 ETFs incl. SPY & 0 ETF ch18 stock-macro leaks!
    syn_csv = (
        tmp_path / "external_v13" / "us_delisted" / "raw" / "dolt_stocks" / "symbol_sealed.csv"
    )
    syn_csv.parent.mkdir(parents=True, exist_ok=True)
    syn_csv.write_text(
        "act_symbol,is_etf\nSPY,1\nQQQ,true\nAAPL,0\nBAD,\n",
        encoding="utf-8",
    )
    syn_etfs = _load_us_etf_symbols(tmp_path)
    assert syn_etfs == {"SPY", "QQQ"}
    live_dolt_csv = (
        DEFAULT_STATE_ROOT
        / "external_v13"
        / "us_delisted"
        / "raw"
        / "dolt_stocks"
        / "symbol_sealed.csv"
    )
    if live_dolt_csv.is_file():
        us_etfs = _load_us_etf_symbols(DEFAULT_STATE_ROOT)
        assert "SPY" in us_etfs
    us_qm_a = _load_json("quantmind_antiflood_overlay_audit.json")["US"]
    etf_aud = us_qm_a["us_etf_catalog_audit"]
    assert etf_aud["n_etf_slots_classified"] == 4341
    assert etf_aud["spy_slot_idx"] == 3453
    assert etf_aud["spy_instrument_type"] == "INDEX_ETF_HEDGE"
    assert etf_aud["n_etf_full_csr_rows_with_stock_macro_ch18_nonzero"] == 0
    assert etf_aud["n_etf_persisted_csr_rows_with_stock_macro_ch18_nonzero"] == 0

    # 7. P1-5: Same-day null-accession 8-K (10:00) vs 8-K/A (15:00) yield distinct sha256 keys!
    ts_10 = int(dt.datetime(2020, 5, 10, 10, 0, 0, tzinfo=dt.UTC).timestamp() * 1e9)
    ts_15 = int(dt.datetime(2020, 5, 10, 15, 0, 0, tzinfo=dt.UTC).timestamp() * 1e9)
    k_orig = _synthesize_content_accession_key(
        "8k", "XYZ", pub_ts_ns=ts_10, form="8-K", items_raw="2.02", headline="earnings release"
    )
    k_amend = _synthesize_content_accession_key(
        "8k", "XYZ", pub_ts_ns=ts_15, form="8-K/A", items_raw="2.02", headline="earnings release"
    )
    k_same_t_amend = _synthesize_content_accession_key(
        "8k", "XYZ", pub_ts_ns=ts_10, form="8-K/A", items_raw="2.02", headline="earnings release"
    )
    assert k_orig != k_amend
    assert k_orig != k_same_t_amend

    # 8. P1-7: Adding ONE genuinely tradable cell to mask trips excess quarantine counter!
    us_mod_dir = V14_ROOT / "store" / "US" / "modern"
    if (us_mod_dir / "manifest.json").is_file():
        mask_copy_p = tmp_path / "excess_mask.parquet"
        base_mask_df = pq.read_table(
            DEFAULT_OVERLAY_ROOT / "stale_close_quarantine_mask.parquet"
        ).to_pandas()
        # Find a genuinely tradable US cell at session 1000 where asset also trades at session 1001!
        pick_s = 1000
        us_man = json.loads((us_mod_dir / "manifest.json").read_text(encoding="utf-8"))
        us_sess = np.asarray(us_man["sessions"], dtype=np.int64).reshape(-1, 4)
        c0_dir = us_mod_dir / str(us_man["chunks"][int(us_sess[pick_s, 0])]["dir"])
        a0 = np.load(c0_dir / "asset_ids.npy", mmap_mode="r").reshape(-1)[
            int(us_sess[pick_s, 1]) : int(us_sess[pick_s, 2])
        ]
        tv0 = np.load(c0_dir / "target_valid_mask.npy", mmap_mode="r").reshape(-1)[
            int(us_sess[pick_s, 1]) : int(us_sess[pick_s, 2])
        ]
        c1_dir = us_mod_dir / str(us_man["chunks"][int(us_sess[pick_s + 1, 0])]["dir"])
        a1 = np.load(c1_dir / "asset_ids.npy", mmap_mode="r").reshape(-1)[
            int(us_sess[pick_s + 1, 1]) : int(us_sess[pick_s + 1, 2])
        ]
        n_eq_us = int(us_man["meta"]["splits_meta"]["n_equity_tickers"])
        import pandas as pd

        a1_set = set(a1.tolist())
        tradable_cand = [
            int(a)
            for a, t in zip(a0.tolist(), tv0.tolist(), strict=True)
            if a < n_eq_us and bool(t) and a in a1_set
        ]
        assert tradable_cand
        pick_lid = tradable_cand[0]
        mm_us = pq.read_table(
            DEFAULT_OVERLAY_ROOT / "asset_uid_master_map.parquet",
            columns=["universe", "legacy_asset_id", "asset_uid"],
            filters=[("universe", "==", "US_2000_MODERN")],
        ).to_pandas()
        pick_uid = int(mm_us.loc[mm_us["legacy_asset_id"] == pick_lid, "asset_uid"].iloc[0])
        extra_row = base_mask_df.iloc[[0]].copy()
        extra_row["market"] = "US"
        extra_row["asset_uid"] = pick_uid
        extra_row["legacy_asset_id"] = pick_lid
        extra_row["decision_session_idx"] = pick_s
        extra_row["quarantine_target_valid"] = True
        pq.write_table(
            pa.Table.from_pandas(
                pd.concat([base_mask_df, extra_row], ignore_index=True), preserve_index=False
            ),
            mask_copy_p,
        )
        us_excess = audit_stale_close_overlay_roundtrip_reader(
            V14_ROOT,
            "US",
            mask_copy_p,
            master_map_path=DEFAULT_OVERLAY_ROOT / "asset_uid_master_map.parquet",
            apply_overlay=True,
            exit_margin_sessions=20,
        )
        assert us_excess["n_excess_quarantine_tradable_cells"] == 1
        assert us_excess["n_excess_quarantine_cells"] == 1
        assert us_excess["n_total_stale_transitions"] == 0

    # 9. P1-8: Malformed CSR rows (raw_ch18=NaN & z_ch18=1, OR mask=[2, 2]) MUST fail readback!
    from mars_titan.data.quantmind_v2_v14 import QUANTMIND_V2_FEATURE_NAMES

    def _write_syn_csr(out_p: Path, ev_b: int, ca_b: int, raw18: float, z18: float) -> None:
        cols: dict[str, Any] = {
            "session_idx": pa.array([0], type=pa.int32()),
            "session_epoch": pa.array([19_000], type=pa.int32()),
            "asset_id": pa.array([0], type=pa.int32()),
            "asset_uid": pa.array([100], type=pa.int64()),
            "event_day_mask": pa.array([ev_b], type=pa.uint8()),
            "carry_state_mask": pa.array([ca_b], type=pa.uint8()),
        }
        for i, nm in enumerate(QUANTMIND_V2_FEATURE_NAMES):
            cols[f"raw_{nm}"] = pa.array([raw18 if i == 18 else 0.0], type=pa.float32())
            cols[f"z_{nm}"] = pa.array([z18 if i == 18 else 0.0], type=pa.float32())
        pq.write_table(pa.table(cols), out_p)

    nan_csr_p = tmp_path / "nan_csr.parquet"
    _write_syn_csr(nan_csr_p, 1, 1, float("nan"), 1.0)
    rb_nan = read_quantmind_v15_dual_mask_csr(nan_csr_p)
    assert rb_nan["n_nonfinite_raw_rows"] == 1
    assert rb_nan["ch18_inactive_z_violations"] == 1
    assert rb_nan["all_24ch_inactive_z_violations"] >= 2

    bad_mask_csr_p = tmp_path / "bad_mask_csr.parquet"
    _write_syn_csr(bad_mask_csr_p, 2, 2, 0.0, 0.0)
    rb_bm = read_quantmind_v15_dual_mask_csr(bad_mask_csr_p)
    assert rb_bm["n_invalid_mask_domain_rows"] == 1
    assert rb_bm["all_24ch_inactive_z_violations"] >= 1

    # 10. P2-1: Unparseable non-null last_date fails closed; Feb 29 leap day preserved!
    bad_end_pq = tmp_path / "bad_last_date.parquet"
    pq.write_table(
        pa.table({"first_date": ["2020-01-01", "2020-06-01"], "last_date": ["not-a-date", "bad"]}),
        bad_end_pq,
        write_statistics=["first_date"],
    )
    meta_bad_end = _inspect_parquet_metadata(bad_end_pq)
    assert meta_bad_end["date_bound_status"] == "unverified_bounds"

    leap_pq = tmp_path / "leap_day.parquet"
    pq.write_table(pa.table({"year": [2020], "month": [2], "day": [29]}), leap_pq)
    meta_leap = _inspect_parquet_metadata(leap_pq)
    assert meta_leap["date_bound_status"] == "verified_date_col_scan"
    assert meta_leap["min_date"] == "2020-02-29"
    assert meta_leap["max_date"] == "2020-02-29"

    # 11. P2-3: Report breakdown explicitly splits 3 zero-support cells from sparse positive cells!
    rep_md = render_full_dataset_audit_markdown(clean_res)
    assert "zero-support cells (`active_rows == 0`" in rep_md
    assert "with measurable positive active support" in rep_md

    # 12. P1-6: Refresh re-verifies BOTH CSR parquets LIVE!
    qm_live = reverify_quantmind_csr_parquets_on_disk(
        FullDatasetAuditConfig(state_root=DEFAULT_STATE_ROOT, overlay_root=DEFAULT_OVERLAY_ROOT),
        _load_json("quantmind_antiflood_overlay_audit.json"),
    )
    for mkt in ("US", "CN"):
        rb_m = qm_live[mkt]["v15_dual_mask_csr_gate_qm3"]["persisted_dual_mask_csr_receipt"]
        assert rb_m["readback_verified_sha256"] == _sha256_file(
            DEFAULT_OVERLAY_ROOT / f"quantmind_v15_dual_mask_csr_{mkt}.parquet"
        )
        assert rb_m["readback_n_invalid_mask_domain_rows"] == 0
        assert rb_m["readback_n_nonfinite_csr_rows"] == 0


def test_pass5a_fda_all_p0_p1_p2_surgical_closures(tmp_path: Path) -> None:
    """Comprehensive targeted witnesses for ALL Pass 5A-FDA 1 P0 + 6 P1 + 4 P2 closures."""
    scripts_dir = str(REPO_ROOT / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    from v15_full_dataset_census_and_overlay import (
        evaluate_domain3_certification_gates,
        render_full_dataset_audit_markdown,
    )
    from v15_full_dataset_census_and_overlay import main as cli_main

    from mars_titan.data.quantmind_v2_v14 import QUANTMIND_V2_FEATURE_NAMES

    manifest = _load_json("overlays_manifest_sha256.json")
    clean_res: dict[str, Any] = {
        "manifest_generated_utc": manifest["generated_utc"],
        "elapsed_seconds": 1.0,
        "overlay_root": str(DEFAULT_OVERLAY_ROOT),
        "total_overlay_bytes": int(manifest["total_overlay_bytes_excluding_manifest"]),
        "total_overlay_mib": round(
            int(manifest["total_overlay_bytes_excluding_manifest"]) / (1024 * 1024), 3
        ),
        "v14_census": _load_json("v14_complete_172_chunk_census.json"),
        "uid_audit": _load_json("asset_uid_master_map_audit.json"),
        "delist_audit": _load_json("delisting_quarantine_audit.json"),
        "h1y_calendars": _load_json("shifted_h1y_calendars.json"),
        "eastmoney_audit": _load_json("eastmoney_clean_schema_audit.json"),
        "quantmind_audit": _load_json("quantmind_antiflood_overlay_audit.json"),
        "mode_a_inventory": _load_json("full_disk_mode_a_inventory.json"),
        "mode_b_inventory": _load_json("modeB_inventory_only.json"),
        "written_files": copy.deepcopy(manifest["files"]),
    }

    # 1. P0-1: Null session_epoch -> SealViolationError; mask=(0,0) raw_ch0=999/raw_ch19=888,
    # mask=(1,0), and |z|=9.0 -> flagged by read_quantmind_v15_dual_mask_csr!
    def _mk_csr_pq(
        out_p: Path,
        *,
        ep_val: int | None = 19_000,
        ev_b: int = 0,
        ca_b: int = 1,
        raw_overrides: Mapping[int, float] | None = None,
        z_overrides: Mapping[int, float] | None = None,
    ) -> None:
        raw_ov = raw_overrides or {}
        z_ov = z_overrides or {}
        cols: dict[str, Any] = {
            "session_idx": pa.array([0], type=pa.int32()),
            "session_epoch": pa.array([ep_val], type=pa.int32()),
            "asset_id": pa.array([0], type=pa.int32()),
            "asset_uid": pa.array([100], type=pa.int64()),
            "event_day_mask": pa.array([ev_b], type=pa.uint8()),
            "carry_state_mask": pa.array([ca_b], type=pa.uint8()),
        }
        for i, nm in enumerate(QUANTMIND_V2_FEATURE_NAMES):
            cols[f"raw_{nm}"] = pa.array([float(raw_ov.get(i, 0.0))], type=pa.float32())
            cols[f"z_{nm}"] = pa.array([float(z_ov.get(i, 0.0))], type=pa.float32())
        pq.write_table(pa.table(cols), out_p)

    null_ep_p = tmp_path / "null_epoch_csr.parquet"
    _mk_csr_pq(null_ep_p, ep_val=None, ev_b=0, ca_b=1)
    with pytest.raises(SealViolationError, match="null session_epoch"):
        read_quantmind_v15_dual_mask_csr(null_ep_p)

    mask00_p = tmp_path / "mask00_csr.parquet"
    _mk_csr_pq(mask00_p, ev_b=0, ca_b=0, raw_overrides={0: 999.0, 19: 888.0})
    rb00 = read_quantmind_v15_dual_mask_csr(mask00_p)
    assert rb00["n_invalid_mask_domain_rows"] == 1
    assert rb00["ch0_17_raw_carry_only_violations"] == 1
    assert rb00["ch19_23_raw_inactive_violations"] == 1
    assert rb00["all_24ch_inactive_z_violations"] >= 3

    mask10_p = tmp_path / "mask10_csr.parquet"
    _mk_csr_pq(mask10_p, ev_b=1, ca_b=0, raw_overrides={19: 1.5})
    rb10 = read_quantmind_v15_dual_mask_csr(mask10_p)
    assert rb10["n_invalid_mask_domain_rows"] == 1
    assert rb10["ch19_23_raw_inactive_violations"] == 1

    zgt8_p = tmp_path / "zgt8_csr.parquet"
    _mk_csr_pq(zgt8_p, ev_b=1, ca_b=1, z_overrides={19: 9.0})
    rb_z = read_quantmind_v15_dual_mask_csr(zgt8_p)
    assert rb_z["n_z_out_of_clip_bound_rows"] == 1
    assert rb_z["all_24ch_inactive_z_violations"] >= 1

    # P0-1: Deleting readback_verified_sha256 MUST fail _verify_published_overlay_digests_on_disk!
    qm_no_rb_sha = copy.deepcopy(clean_res["quantmind_audit"])
    del qm_no_rb_sha["US"]["v15_dual_mask_csr_gate_qm3"]["persisted_dual_mask_csr_receipt"][
        "readback_verified_sha256"
    ]
    with pytest.raises(RuntimeError, match="QuantMind US CSR readback digest mismatch"):
        _verify_published_overlay_digests_on_disk(
            DEFAULT_OVERLAY_ROOT,
            clean_res["written_files"],
            delist_audit=clean_res["delist_audit"],
            qm_audit=qm_no_rb_sha,
        )

    # P0-1 (Live Data Check E): Wiping US & CN CSR Parquets to 0 rows -> CLI MUST exit 1 ("FAIL")!
    if (V14_ROOT / "store" / "US" / "modern" / "manifest.json").is_file() and (
        V14_ROOT / "store" / "CN" / "modern" / "manifest.json"
    ).is_file():
        ov_empty = tmp_path / "ov_empty_csr"
        ov_empty.mkdir(parents=True)
        for p in DEFAULT_OVERLAY_ROOT.iterdir():
            if p.is_file():
                shutil.copy2(p, ov_empty / p.name)
        for mkt_k in ("US", "CN"):
            cp = ov_empty / f"quantmind_v15_dual_mask_csr_{mkt_k}.parquet"
            empty_tbl = pq.read_table(cp).slice(0, 0)
            pq.write_table(empty_tbl, cp)
        rc_empty = cli_main(
            [
                "--state-root",
                str(DEFAULT_STATE_ROOT),
                "--overlay-root",
                str(ov_empty),
                "--report-path",
                str(tmp_path / "empty_report.md"),
                "--refresh-inventory-and-report",
            ]
        )
        assert rc_empty == 1

    # 2. P1-1: Forged Gate_QM_3 booleans, missing US ETF ch18 key, and tampered H_1Y MUST FAIL!
    forged = copy.deepcopy(clean_res)
    for mkt_k in ("US", "CN"):
        for ed in forged["quantmind_audit"][mkt_k]["v15_dual_mask_csr_gate_qm3"]["by_era"].values():
            ed["era_low_support_fallback_rate"] = 0.0
            for ch in ed["channels"].values():
                ch["strict_channel_passed"] = True
    c_v = forged["quantmind_audit"]["combined_strict_gate_qm3_verdict"]
    c_v.update(
        n_cells_passed=144,
        n_cells_failed=0,
        n_dense_core_failures=0,
        strict_all_144_market_era_channel_cells_passed=True,
        dense_core_60_market_era_channel_cells_passed=True,
    )
    g_forged = evaluate_domain3_certification_gates(forged)
    assert g_forged["gate_qm3_verdict_consistent_with_cells_passed"] is False
    assert g_forged["gate_qm3_strict_all_144_cells_passed"] is False
    assert g_forged["overall_certification_status"] == "FAIL"

    no_etf = copy.deepcopy(clean_res)
    del no_etf["quantmind_audit"]["US"]["v15_dual_mask_csr_gate_qm3"][
        "persisted_dual_mask_csr_receipt"
    ]["readback_n_us_etf_stock_macro_ch18_nonzero"]
    g_no_etf = evaluate_domain3_certification_gates(no_etf)
    assert g_no_etf["gate_quantmind_24ch_mask_readback_passed"] is False
    assert g_no_etf["overall_certification_status"] == "FAIL"

    bad_h1y_max = copy.deepcopy(clean_res)
    bad_h1y_max["h1y_calendars"]["per_asset_h1y_maturity"]["CRYPTO_PRE2024"]["phases"]["eval"][
        "max_realized_label_avail_ts_ns"
    ] = SEAL_CUTOFF_TS_NS
    assert (
        evaluate_domain3_certification_gates(bad_h1y_max)[
            "gate_h1y_calendars_and_realized_seal_passed"
        ]
        is False
    )

    bad_h1y_empty_tr = copy.deepcopy(clean_res)
    bad_h1y_empty_tr["h1y_calendars"]["per_asset_h1y_maturity"]["CRYPTO_PRE2024"][
        "eval_asset_settlement_traces"
    ] = []
    assert (
        evaluate_domain3_certification_gates(bad_h1y_empty_tr)[
            "gate_h1y_calendars_and_realized_seal_passed"
        ]
        is False
    )

    # 3. P1-2: Ambiguous reused ticker in mixed-instrument_type catalog dropped via continue!
    sec_amb = tmp_path / "sec_amb"
    sec_amb.mkdir()
    pq.write_table(
        pa.table(
            {
                "cik": ["0000011111"],
                "ticker": ["XYZ"],
                "valid_from": [dt.date(2000, 1, 1)],
                "valid_to": [dt.date(2023, 12, 31)],
            }
        ),
        sec_amb / "entity_map.parquet",
    )
    t_amb = dt.datetime(2020, 6, 1, 14, 0, tzinfo=dt.UTC)
    pq.write_table(
        pa.table(
            {
                "cik": ["0000011111"],
                "form": ["8-K"],
                "accession_no": ["acc-amb-1"],
                "accepted_at": [t_amb],
                "knowledge_date": [t_amb],
                "filing_date": [dt.date(2020, 6, 1)],
                "report_date": [dt.date(2020, 6, 1)],
                "items_raw": ["2.02"],
                "primary_document_description": ["Ambig"],
            }
        ),
        sec_amb / "filings.parquet",
    )
    d10 = (dt.date(2010, 1, 1) - dt.date(1970, 1, 1)).days
    d23 = (dt.date(2023, 12, 31) - dt.date(1970, 1, 1)).days
    s_idx_amb = _build_disk_ticker_slot_index(
        ["XYZ", "XYZ"],
        {0: 9001, 1: 9002},
        instrument_types=["SINGLE_STOCK_US", "INDEX_ETF_HEDGE"],
        lifespan_days_by_legacy_id={0: (d10, d23), 1: (d10, d23)},
    )
    evs_amb, st_amb = _load_us_sec_8k_causal_v15(
        sec_amb, tickers=["XYZ", "XYZ"], slot_index=s_idx_amb
    )
    assert st_amb["n_ambiguous_slot_blocked"] == 1
    assert len(evs_amb) == 0
    dev_amb = (dt.date(2020, 6, 1) - dt.date(1970, 1, 1)).days
    csr_amb = _build_v15_dual_mask_csr_from_events(
        evs_amb,
        session_epochs=np.array([dev_amb, dev_amb + 1], dtype=np.int64),
        tickers=["XYZ", "XYZ"],
        uid_by_legacy_id={0: 9001, 1: 9002},
        market="US",
        instrument_types=["SINGLE_STOCK_US", "INDEX_ETF_HEDGE"],
    )
    assert csr_amb["n_mapped_asset"] == 0
    assert csr_amb["asset_uids"].tolist() == []

    # Also verify CNINFO drops ambiguous reused ticker via continue!
    cn_amb = tmp_path / "cn_amb"
    cn_amb.mkdir()
    pq.write_table(
        pa.table(
            {
                "announcement_id": ["cn-amb-1"],
                "sec_code": ["600000"],
                "announcement_time_ms": [int(t_amb.timestamp() * 1000)],
                "announcement_date_cst": ["2020-06-01"],
                "announcement_title": ["Ambig CN"],
            }
        ),
        cn_amb / "cninfo_2020_06.parquet",
    )
    cn_s_idx = _build_disk_ticker_slot_index(
        ["600000.SH", "600000.SH"],
        {0: 8001, 1: 8002},
        instrument_types=["SINGLE_STOCK_CN", "INDEX_ETF_HEDGE"],
        lifespan_days_by_legacy_id={0: (d10, d23), 1: (d10, d23)},
    )
    cn_evs_amb, cn_st_amb = _load_cn_cninfo_causal_v15(
        cn_amb, tickers=["600000.SH", "600000.SH"], slot_index=cn_s_idx
    )
    assert cn_st_amb["n_ambiguous_slot_blocked"] == 1
    assert len(cn_evs_amb) == 0

    # 4. P1-3: Fast 4-band filter matches canonical quantmind_causal_v15 on source capitalization!
    ts_p13 = _to_utc_ns(dt.datetime(2023, 6, 1, 14, 0, tzinfo=dt.UTC))
    assert ts_p13 is not None
    evs_p13 = [
        CausalNewsEventV15(
            source="us_sec_8k",
            event_id="s1",
            headline="8-K",
            pub_ts_ns=ts_p13,
            market="US",
            ticker="AAPL",
            asset_uid=1001,
            accession_id="8k|AAPL|0001-23-0001",
            is_filing=True,
            precision=TimestampPrecision.SECOND,
        ),
        CausalNewsEventV15(
            source="US_SEC_8K",
            event_id="s2",
            headline="8-K",
            pub_ts_ns=ts_p13 + 1000,
            market="US",
            ticker="AAPL",
            asset_uid=1001,
            accession_id="8k|AAPL|0001-23-0001",
            is_filing=True,
            precision=TimestampPrecision.SECOND,
        ),
        CausalNewsEventV15(
            source="us_fomc",
            event_id="m1",
            headline="FOMC decision",
            pub_ts_ns=ts_p13,
            market="US",
            ticker=None,
            instrument_type="SINGLE_STOCK_US",
            is_macro=True,
            accession_id="fomc-2023-06",
            precision=TimestampPrecision.SECOND,
        ),
        CausalNewsEventV15(
            source="US_FOMC",
            event_id="m2",
            headline="FOMC decision",
            pub_ts_ns=ts_p13 + 1000,
            market="US",
            ticker=None,
            instrument_type="SINGLE_STOCK_US",
            is_macro=True,
            accession_id="fomc-2023-06",
            precision=TimestampPrecision.SECOND,
        ),
    ]
    ref_p13 = filter_and_quarantine_events_causal(evs_p13, seal_ts_ns=SEAL_CUTOFF_TS_NS)
    fast_acc_p13, _, _, _, _, fast_lin_p13 = _run_fast_exact_v15_causal_filter(
        evs_p13, seal_ts_ns=SEAL_CUTOFF_TS_NS
    )
    assert [e.event_id for e in fast_acc_p13] == [e.event_id for e in ref_p13.accepted_events]
    assert fast_lin_p13 == ref_p13.dedup_lineage == {"s1": ["s2"], "m1": ["m2"]}

    # 5. P1-4: Post-2024 & null-ticker entity_map CIK rows block static EDGAR fallback!
    sec_p14 = tmp_path / "sec_p14"
    edg_p14 = tmp_path / "edg_p14"
    sec_p14.mkdir()
    edg_p14.mkdir()
    pq.write_table(
        pa.table(
            {
                "cik": ["0000077777", "0000066666"],
                "ticker": ["FUTURE_2024_TK", None],
                "valid_from": [dt.date(2024, 2, 1), dt.date(2010, 1, 1)],
                "valid_to": [dt.date(2025, 1, 1), dt.date(2023, 12, 31)],
            }
        ),
        sec_p14 / "entity_map.parquet",
    )
    pq.write_table(
        pa.table(
            {
                "cik": ["0000077777", "0000066666"],
                "tickers": ["FUTURE_2024_TK", "NULL_TK_FB"],
            }
        ),
        edg_p14 / "cik_ticker_map.parquet",
    )
    t15 = dt.datetime(2015, 6, 1, 14, 0, tzinfo=dt.UTC)
    pq.write_table(
        pa.table(
            {
                "cik": ["0000077777", "0000066666"],
                "form": ["8-K", "8-K"],
                "accession_no": ["acc-2015-1", "acc-2015-2"],
                "accepted_at": [t15, t15],
                "knowledge_date": [t15, t15],
                "filing_date": [dt.date(2015, 6, 1), dt.date(2015, 6, 1)],
                "report_date": [dt.date(2015, 6, 1), dt.date(2015, 6, 1)],
                "items_raw": ["2.02", "2.02"],
                "primary_document_description": ["2015 filing", "2015 null-tk"],
            }
        ),
        sec_p14 / "filings.parquet",
    )
    evs_p14, st_p14 = _load_us_sec_8k_causal_v15(
        sec_p14, tickers=["FUTURE_2024_TK", "NULL_TK_FB"], edgar_dir=edg_p14
    )
    assert evs_p14 == []
    assert st_p14["n_filings_from_unbounded_edgar_fallback"] == 0
    assert st_p14["ciks_blocked_from_unbounded_fallback"] == 2

    # 6. P1-5: _extract_canonical_accession_id preserves form when raw_key is None/empty!
    k_8k = _extract_canonical_accession_id(
        "us_sec_8k",
        None,
        "e1",
        ticker="XYZ",
        pub_ts_ns=1_685_628_000_000_000_000,
        form="8-K",
        items_raw="2.02",
        headline="earnings",
    )
    k_8ka = _extract_canonical_accession_id(
        "us_sec_8k",
        None,
        "e2",
        ticker="XYZ",
        pub_ts_ns=1_685_628_000_000_000_000,
        form="8-K/A",
        items_raw="2.02",
        headline="earnings",
    )
    assert k_8k != k_8ka

    # 7. P1-6: Post-seal or pre-confirmation new follow-up raises SealViolationError BEFORE write,
    # AND _build_quarantine_mask_table has ZERO whole-tape last_t lookahead on two-tape stores!
    fup_seal_p = tmp_path / "fup_seal.parquet"
    d_lt = (dt.date(2020, 3, 10) - dt.date(1970, 1, 1)).days
    lt_ns = session_close_ts_ns(MarketId.US_EQ, d_lt)
    ct_ns = session_close_ts_ns(MarketId.US_EQ, d_lt + 28)
    bad_seal_row = {
        "asset_uid": 1001,
        "asset_uid_hex": "0x00000000000003e9",
        "legacy_asset_id": 5,
        "ticker": "SEALX",
        "last_traded_session_idx": 100,
        "last_traded_date": "2020-03-10",
        "last_traded_close_ts_ns": lt_ns,
        "exit_confirmed_session_idx": 120,
        "exit_confirmation_ts_ns": ct_ns,
        "sec_item_code": "3.01",
        "sec_effective_ts_ns": SEAL_CUTOFF_TS_NS + 1000,
        "followup_avail_ts_ns": SEAL_CUTOFF_TS_NS + 1000,
        "followup_delay_days": 1000.0,
        "cumulative_has_sec_8k_103": False,
        "cumulative_has_sec_8k_301": True,
        "cumulative_has_sec_8k_201": False,
        "revised_effective_exchange_tier": "UNKNOWN",
        "revised_dlret_tier": 2,
        "revised_dlret_tier_name": "IMPUTED_EXCHANGE_PRIOR",
        "revised_dlret_calibrated_prior": -0.55,
        "revised_p_ruin_prior": 0.5,
    }
    with pytest.raises(SealViolationError, match="Mode A seal"):
        _append_only_persist_delisting_followups(fup_seal_p, [bad_seal_row])
    assert not fup_seal_p.exists()

    bad_pre_row = dict(bad_seal_row, followup_avail_ts_ns=ct_ns, sec_effective_ts_ns=ct_ns)
    with pytest.raises(SealViolationError, match="post-confirmation causality"):
        _append_only_persist_delisting_followups(fup_seal_p, [bad_pre_row])
    assert not fup_seal_p.exists()

    s_days = np.arange(18_000, 18_040, dtype=np.int64)
    scan_tape1 = {
        "market": "US",
        "n_sessions": 40,
        "exit_margin_sessions": 20,
        "session_days": s_days,
        "tickers": ["TAPE0"],
        "last_t": np.array([10], dtype=np.int32),  # never resumes after t=10
        "transitions": [(10, 0, 0.0)],
    }
    scan_tape2 = {
        "market": "US",
        "n_sessions": 40,
        "exit_margin_sessions": 20,
        "session_days": s_days,
        "tickers": ["TAPE0"],
        "last_t": np.array([35], dtype=np.int32),  # resumes at t=25..35
        "transitions": [(10, 0, 0.0)],
    }
    mt1 = _build_quarantine_mask_table([(scan_tape1, {0: 555})]).to_pydict()
    mt2 = _build_quarantine_mask_table([(scan_tape2, {0: 555})]).to_pydict()
    assert mt1["transition_kind"] == mt2["transition_kind"] == ["stale_next_session_absent"]
    assert (
        mt1["absent_reason_code"]
        == mt2["absent_reason_code"]
        == [int(LabelAbsentReason.DEGENERATE_OR_HALTED)]
    )

    # 8. P2-1: Invalid dates rejected & month-name string footers force exact chronological scan!
    assert _format_stat_date("2023-99", "date") is None
    assert _format_stat_date("202399", "ym") is None
    assert _format_stat_date(20239999, "date") is None

    feb31_pq = tmp_path / "feb31.parquet"
    pq.write_table(pa.table({"year": [2023], "month": [2], "day": [31]}), feb31_pq)
    assert _inspect_parquet_metadata(feb31_pq)["date_bound_status"] == "unverified_bounds"

    mname_pq = tmp_path / "month_names.parquet"
    pq.write_table(
        pa.table({"date": ["Apr 01, 2024", "May 01, 2025", "Sep 01, 2023"]}),
        mname_pq,
        write_statistics=True,
    )
    meta_mn = _inspect_parquet_metadata(mname_pq)
    assert meta_mn["date_bound_status"] == "verified_date_col_scan"
    assert meta_mn["min_date"] == "2023-09-01"
    assert meta_mn["max_date"] == "2025-05-01"

    # 9. P2-2: Exact integer _to_utc_ns witness (zero -24 ns float64 rounding error!)
    t_exact = dt.datetime(2023, 12, 31, 23, 59, 59, 999_999, tzinfo=dt.UTC)
    assert _to_utc_ns(t_exact) == SEAL_CUTOFF_TS_NS - 1_000

    # 10. P2-3: Adding market="BOGUS" row to stale_close_quarantine_mask.parquet MUST FAIL!
    if (V14_ROOT / "store" / "US" / "modern" / "manifest.json").is_file() and (
        V14_ROOT / "store" / "CN" / "modern" / "manifest.json"
    ).is_file():
        bogus_mask_p = tmp_path / "bogus_mask.parquet"
        mdf = pq.read_table(
            DEFAULT_OVERLAY_ROOT / "stale_close_quarantine_mask.parquet"
        ).to_pandas()
        extra = mdf.iloc[[0]].copy()
        extra["market"] = "BOGUS"
        bogus_df = pd.concat([mdf, extra], ignore_index=True)
        bogus_tbl = pa.Table.from_pandas(bogus_df, preserve_index=False)
        pq.write_table(bogus_tbl, bogus_mask_p)
        re_bogus = reverify_stale_close_mask_on_disk(
            FullDatasetAuditConfig(
                state_root=DEFAULT_STATE_ROOT, overlay_root=DEFAULT_OVERLAY_ROOT
            ),
            clean_res["delist_audit"],
            mask_pq_path=bogus_mask_p,
        )
        assert re_bogus["n_unrecognized_or_inactive_mask_rows"] == 1
        assert re_bogus["reader_roundtrip_verified_from_persisted_parquet"] is False

    # 11. P2-4: Non-zero causal interior_stale_transitions_before on AMUB + deterministic render!
    df_del = pq.read_table(
        DEFAULT_OVERLAY_ROOT / "delisting_quarantine_overlay.parquet"
    ).to_pandas()
    amub_int = df_del[df_del["ticker"] == "AMUB"]["interior_stale_transitions_before"].tolist()
    assert len(amub_int) == 12 and max(amub_int) > 0 and amub_int == sorted(amub_int)
    rep_a = render_full_dataset_audit_markdown(clean_res)
    assert f"- **Generated UTC:** `{manifest['generated_utc']}`" in rep_a
    # Reversing dict insertion order in em/ma tables MUST produce bit-for-bit identical Markdown!
    rev_res = copy.deepcopy(clean_res)
    rev_res["eastmoney_audit"]["core_pit_carry_tables"] = dict(
        reversed(list(rev_res["eastmoney_audit"]["core_pit_carry_tables"].items()))
    )
    rev_res["mode_a_inventory"]["datasets"] = dict(
        reversed(list(rev_res["mode_a_inventory"]["datasets"].items()))
    )
    assert render_full_dataset_audit_markdown(rev_res) == rep_a


def test_v15_5_slice2_crsp_74_portfolios_15400_15473_and_portable_docstrings() -> None:
    """V15.5 Slice-2: All 74 CRSP portfolios (15400..15473) -> FM-8=18 & portable docstrings."""
    from mars_titan.v15.data_pipeline.full_dataset_streaming_auditor import (
        DS1_US_CRSP_PORTFOLIO_ID_MAX,
        DS1_US_CRSP_PORTFOLIO_ID_MIN,
        classify_us_century_asset_descriptor,
    )

    # 1. Zero stale hardcoded user-home literal in auditor or coverage test
    aud_src = (
        REPO_ROOT
        / "src"
        / "mars_titan"
        / "v15"
        / "data_pipeline"
        / "full_dataset_streaming_auditor.py"
    ).read_text(encoding="utf-8")
    cov_src = (REPO_ROOT / "tests" / "v15" / "test_full_dataset_coverage.py").read_text(
        encoding="utf-8"
    )
    stale_home = "/home/" + "gpic"
    assert stale_home not in aud_src
    assert stale_home not in cov_src

    # 2. All 74 CRSP portfolio legacy IDs [15400..15473] -> CRSP_PORTFOLIO_1926 (FM-8=18)
    assert DS1_US_CRSP_PORTFOLIO_ID_MIN == 15_400
    assert DS1_US_CRSP_PORTFOLIO_ID_MAX == 15_473
    assert (DS1_US_CRSP_PORTFOLIO_ID_MAX - DS1_US_CRSP_PORTFOLIO_ID_MIN + 1) == 74

    epoch_origin = dt.date(1970, 1, 1)

    def _d(y: int, m: int, d: int) -> int:
        return (dt.date(y, m, d) - epoch_origin).days

    # Specifically verify the 6 post-1962 Ken French portfolios 15468..15473 (1963/1965/1969!)
    post62_cases = [
        (15468, _d(1963, 7, 1)),
        (15469, _d(1963, 7, 1)),
        (15470, _d(1963, 7, 1)),
        (15471, _d(1963, 7, 1)),
        (15472, _d(1965, 7, 1)),
        (15473, _d(1969, 7, 1)),
    ]
    for aid, fd in post62_cases:
        desc = classify_us_century_asset_descriptor(aid, fd)
        assert desc.canonical_symbol == f"KF_PORT_{aid}"
        assert desc.market_id == int(MarketId.US_EQ)
        assert desc.instrument_type == int(InstrumentType.CRSP_PORTFOLIO_1926)
        assert (desc.market_id * 16 + desc.instrument_type) == 18

    # Verify all 74 IDs 15400..15473 classify as CRSP_PORTFOLIO_1926 (even with post-1962 dates)
    for aid in range(15_400, 15_474):
        fd = _d(1926, 7, 1) if aid <= 15_467 else _d(1963, 7, 1)
        desc = classify_us_century_asset_descriptor(aid, fd)
        assert desc.instrument_type == int(InstrumentType.CRSP_PORTFOLIO_1926)
        assert desc.canonical_symbol == f"KF_PORT_{aid}"
        assert (desc.market_id * 16 + desc.instrument_type) == 18

    # Verify non-portfolio post-1962 historical equity 15474 remains US_HIST EQUITY (FM-8=17)
    hist_desc = classify_us_century_asset_descriptor(15_474, _d(1992, 1, 2))
    assert hist_desc.canonical_symbol == "HIST_15474"
    assert hist_desc.instrument_type == int(InstrumentType.SINGLE_STOCK_US)
    assert (hist_desc.market_id * 16 + hist_desc.instrument_type) == 17

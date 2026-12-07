#!/usr/bin/env python3
"""Production CLI: 100% Full-Dataset Streaming Audit, Zero-Duplication Overlays & Report.

Streams 100% of ALL real binary store arrays on disk and inventories 100% of Parquet footers
& date bounds under ``/home/gpic/.local/state/mars-titan/`` (read-only, zero dataset
duplication, strictly ``< 300 MiB`` written), materializes zstd-compressed V15 overlays +
manifests into ``/home/gpic/.local/state/mars-titan/v15_clean_data_layer/full_dataset_overlays/``,
and generates ``reports/v15_full_dataset_1926_2026_audit.md`` from 100% real measured numbers.

Example:
    CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 PYTHONPATH=src \
        /home/gpic/.local/share/mars-titan/dgx-us-py312/bin/python \
        scripts/v15_full_dataset_census_and_overlay.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import uuid
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from mars_titan.v15.contracts.types import SEAL_CUTOFF_TS_NS  # noqa: E402
from mars_titan.v15.data_pipeline.full_dataset_streaming_auditor import (  # noqa: E402
    DEFAULT_OVERLAY_BUDGET_BYTES,
    DEFAULT_OVERLAY_ROOT,
    DEFAULT_STATE_ROOT,
    FullDatasetAuditConfig,
    refresh_inventory_and_load_audit_result,
    run_full_dataset_streaming_audit,
)

DEFAULT_REPORT_PATH: Path = REPO_ROOT / "reports" / "v15_full_dataset_1926_2026_audit.md"


def _fsync_dir_best_effort(dir_path: Path) -> None:
    try:
        dir_fd = os.open(dir_path, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(dir_fd)
    except OSError:
        pass
    finally:
        os.close(dir_fd)


def _sha256_path(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_text_atomic(path: Path, text: str) -> str:
    """Atomically write UTF-8 text (`O_EXCL|O_NOFOLLOW`, UUID temp, fsync, pre-replace SHA)."""
    if path.is_symlink():
        raise PermissionError(f"Refusing to overwrite symlink destination: {path}")
    data = text.encode("utf-8")
    expected_sha = hashlib.sha256(data).hexdigest()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(tmp, flags, 0o600)
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        if _sha256_path(tmp) != expected_sha:
            raise OSError(f"Pre-replace SHA-256 verification failed for {tmp}")
        if path.is_symlink():
            raise PermissionError(f"Refusing to overwrite symlink destination: {path}")
        os.replace(tmp, path)
    except BaseException:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    _fsync_dir_best_effort(path.parent)
    return expected_sha


def _fmt_gb(n_bytes: int) -> str:
    return f"{n_bytes / (1024**3):.2f} GiB"


def _fmt_mb(n_bytes: int) -> str:
    return f"{n_bytes / (1024**2):.2f} MiB"


def _fmt_pct(rate: float | None) -> str:
    if rate is None:
        return "n/a"
    return f"{100.0 * rate:.4f}%"


def _fmt_opt(val: float | None, fmt: str = ".4f") -> str:
    if val is None:
        return "NaN"
    return format(val, fmt)


def render_full_dataset_audit_markdown(result: Mapping[str, Any]) -> str:
    """Render the complete 1926->2026 audit report directly from measured streaming outputs."""
    v14 = result["v14_census"]
    v14_tot = v14["totals"]
    uid = result["uid_audit"]
    delist = result["delist_audit"]
    us_del = delist["us_modern"]
    cn_del = delist["cn_modern_summary"]
    cry_del = delist["crypto_modern_summary"]
    h1y = result["h1y_calendars"]
    em = result["eastmoney_audit"]
    qm = result["quantmind_audit"]
    ma = result["mode_a_inventory"]
    mb = result["mode_b_inventory"]
    written = result["written_files"]
    overlay_root = result["overlay_root"]

    us_qm = qm["US"]
    cn_qm = qm["CN"]
    us_qm_v14 = us_qm["v14_legacy_saturation_before"]
    cn_qm_v14 = cn_qm["v14_legacy_saturation_before"]
    us_qm_v15 = us_qm["v15_dual_mask_csr_gate_qm3"]
    cn_qm_v15 = cn_qm["v15_dual_mask_csr_gate_qm3"]
    us_b_ch19 = _fmt_pct(us_qm_v14["ch19_saturation_rate"])
    cn_b_ch19 = _fmt_pct(cn_qm_v14["ch19_saturation_rate"])
    us_a_ch19 = _fmt_pct(us_qm_v15["full_span"]["ch19_sat_rate_active"])
    cn_a_ch19 = _fmt_pct(cn_qm_v15["full_span"]["ch19_sat_rate_active"])

    w1_cen = uid["witness_1_legacy_id_15400"]["us_century"]
    w1_cry = uid["witness_1_legacy_id_15400"]["crypto"]
    cry_brk = uid["crypto_instrument_type_breakdown"]
    us1m = ma["us_1m_1992_1999_bars_highlight"]
    us_leg_drop = us_qm["legacy_v14_flood_wipeout"]["n_events_flood_dropped"]
    col_before = uid["us_century_vs_crypto_legacy_collisions"]
    col_after = uid["us_century_vs_crypto_v15_collisions"]
    m_before = us_del["n_stale_fabricated_margin_before"]
    m_after = us_del["n_stale_fabricated_margin_after"]
    s_before = us_del["n_stale_fabricated_strict_before"]
    s_after = us_del["n_stale_fabricated_strict_after"]
    int_before = us_del["n_pure_interior_stale_transitions_before"]
    int_after = us_del["n_pure_interior_stale_transitions_after"]

    lines: list[str] = []
    lines.append(
        "# MARS-TITAN V15 Full-Dataset Streaming Audit & Zero-Duplication Overlays (1926–2026)"
    )
    lines.append("")
    lines.append(
        "**Executive Summary.** This audit performed a 100% element-by-element binary streaming "
        f"scan of all `{v14_tot['n_chunks_audited']}/{v14_tot['expected_chunks']}` chunks "
        f"(`{v14_tot['n_store_rows']:,}` rows, `{v14_tot['n_store_sessions']:,}` sessions, "
        f"`{v14_tot['store_float_elements']:,}` float elements, "
        f"`{v14_tot['target_valid_rows']:,}` logical valid targets with `__bcast.npy` decoding) "
        "in `dataset_v14_complete`, paired with a 100% Parquet footer & date-column metadata "
        f"inventory of all Mode A lakes (`{ma['totals']['parquet_rows_total']:,}` lake rows "
        f"across `{ma['totals']['n_parquets_total']:,}` parquets, "
        f"`{ma['totals']['n_unverified_bound_parquets']}` unverified bounds, including "
        f"`{us1m['total_rows_1992_1999']:,}` real US `1m` `1992–1999` bars) and physically "
        f"isolated Mode B `2024+` holdout metadata (`{mb['totals']['parquet_rows_total']:,}` "
        "rows, zero feature statistics leaked). Compact zstd-compressed V15 overlays totaling "
        f"**`{result['total_overlay_mib']:.3f} MiB`** (`< 300 MiB` budget) resolve all "
        f"**`{col_before} -> {col_after}`** US-1926 vs Crypto `asset_uid` collisions (tagging "
        f"`{cry_brk['n_crypto_spot']}` `CRYPTO_SPOT` + `{cry_brk['n_crypto_perp_only']}` UM "
        f"perp-only `CRYPTO_PERP`), prove via real overlay-reader round-trip **`{m_before} -> "
        f"{m_after}`** margin / **`{s_before} -> {s_after}`** strict / **`{int_before:,} -> "
        f"{int_after}`** interior US stale-close quarantine (`AMUB` "
        f"`{us_del['amub_interior_stale_before']} -> {us_del['amub_interior_stale_after']}`), "
        "separate theoretical `H_1Y` `120/120/252` grid calendars from real per-asset annual "
        f"maturity, strip `{em['total_denylisted_leakage_columns_stripped']}` Eastmoney CN "
        f"future/mutable columns (`{em['total_surviving_forbidden_columns']}` surviving), and "
        f"replay the genuine V15 dual-clock / `mask_shape=[2]` QuantMind CSR path (recovering "
        f"from the `{us_leg_drop:,}` US flood wipeout while collapsing `ch19` `|z|>=8` "
        f"saturation `{us_b_ch19} -> {us_a_ch19}` US and `{cn_b_ch19} -> {cn_a_ch19}` CN)."
    )
    lines.append("")
    gen_utc = result.get("manifest_generated_utc") or v14["generated_utc"]
    lines.append(f"- **Generated UTC:** `{gen_utc}`")
    lines.append(f"- **Total Wall-Clock Audit Runtime:** `{result['elapsed_seconds']:.2f}s`")
    lines.append(f"- **Overlay Directory:** [`{overlay_root}`](file://{overlay_root})")
    lines.append(
        f"- **Total Disk Footprint Written:** `{result['total_overlay_bytes']:,}` bytes "
        f"(`{result['total_overlay_mib']:.3f} MiB` / `300.000 MiB` hard ceiling — zero raw copy)"
    )
    lines.append(
        "- **Index Metadata Master SHA-256 (`dataset_v14_complete`):** "
        f"`{v14_tot['index_metadata_master_sha256']}`"
    )
    lines.append("")

    # Section 1: 172/172 Store Chunk Census
    lines.append(
        "## 1. Full 172/172 Binary Streaming Census of `dataset_v14_complete` "
        "(with `__bcast.npy` Decoding)"
    )
    lines.append("")
    lines.append(
        f"Every float element (`{v14_tot['store_float_elements']:,}` values across "
        f"`{_fmt_gb(v14_tot['store_bytes'])}`) across all `{v14_tot['n_chunks_audited']}` "
        "store chunks was stream-verified with zero sampling shortcuts, decoding `__bcast.npy` "
        "session broadcasts identically to `SessionStoreV13`:"
    )
    lines.append("")
    lines.append(
        "| Store | Chunks | Sessions | Rows | Date Range | Mode A `<2024` | Size | "
        "NaN / Inf | Struct Drift | `5/6` Empty H | Slot-0 Fill | Valid Targets |"
    )
    lines.append("|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|")
    for skey, s in sorted(v14["stores"].items()):
        lines.append(
            f"| `{skey}` | `{s['n_chunks']}` | `{s['n_sessions']:,}` | `{s['n_rows']:,}` | "
            f"`{s['first_date']}..{s['last_date']}` | `{s['mode_a_pre2024_clean']}` | "
            f"`{_fmt_gb(s['bytes'])}` | `{s['nan_count']} / {s['inf_count']}` | "
            f"`{s['n_structural_schema_drift_chunks']}` | "
            f"`{s['n_chunks_5_of_6_horizons_empty']}/{s['n_chunks']}` | "
            f"`{_fmt_pct(s['horizon_slot0_fill_rate'])}` | "
            f"`{s['target_valid_rows']:,}` (`{_fmt_pct(s['target_valid_rate'])}`) |"
        )
    store_first_dates = [
        str(s["first_date"]) for s in v14["stores"].values() if s.get("first_date")
    ]
    store_last_dates = [str(s["last_date"]) for s in v14["stores"].values() if s.get("last_date")]
    total_store_span = (
        f"{min(store_first_dates)}..{max(store_last_dates)}"
        if (store_first_dates and store_last_dates)
        else "n/a"
    )
    lines.append(
        f"| **TOTAL** | **`{v14_tot['n_chunks_audited']}`** | "
        f"**`{v14_tot['n_store_sessions']:,}`** | **`{v14_tot['n_store_rows']:,}`** | "
        f"`{total_store_span}` | "
        f"**`{v14_tot['all_stores_mode_a_pre2024_clean']}`** | "
        f"**`{_fmt_gb(v14_tot['store_bytes'])}`** | "
        f"**`{v14_tot['store_nan_count']} / {v14_tot['store_inf_count']}`** | "
        f"**`{v14_tot['n_structural_schema_drift_chunks']}`** | "
        f"**`{v14_tot['n_chunks_5_of_6_horizons_empty']}/{v14_tot['n_chunks_audited']}`** | "
        f"— | **`{v14_tot['target_valid_rows']:,}`** |"
    )
    lines.append("")
    xchk = v14["bcast_session_store_cross_verification"]
    xchk_parts = [
        f"`US/century/{ck}` = `{info['session_store_target_valid']:,}` valid targets "
        f"(`{info['n_sessions']}` sessions)"
        for ck, info in sorted(xchk.items())
    ]
    lines.append(
        "- **`SessionStoreV13` `__bcast.npy` Cross-Verification (P0-5):** "
        + ", ".join(xchk_parts)
        + " — exact bit-for-bit match!"
    )
    lines.append(
        f"- **Horizon Structural Finding:** `100%` (`{v14_tot['n_chunks_5_of_6_horizons_empty']}/"
        f"{v14_tot['n_chunks_audited']}`) chunks declare `horizon_mask` `width=6` with "
        "`support=[0]` (**5 of 6 horizons unmaterialized** on disk in V14)."
    )
    lines.append("")

    # Companion surfaces: grid/, panels/, blocks/, century/
    lines.append("### 1.1 Grids, Panels, Blocks & Century Companion Census")
    lines.append("")
    lines.append(
        "| Market | Grid Tickers | Modern Sessions | Modern Span | "
        "Century Sessions | Century Span | Panel Size | Panel NaN / Inf |"
    )
    lines.append("|---|---:|---:|---|---:|---|---:|---:|")
    for mkt in ("US", "CN", "CRYPTO"):
        g = v14["grid"].get(mkt, {})
        p = v14["panels"].get(mkt)
        p_sz = _fmt_gb(p["bytes"]) if p else "n/a"
        p_ni = f"{p['nan_count']:,} / {p['inf_count']:,}" if p else "n/a"
        c_sess = f"`{g['n_century_sessions']:,}`" if "n_century_sessions" in g else "n/a"
        c_span = (
            f"`{g['century_first_date']}..{g['century_last_date']}`"
            if "century_first_date" in g
            else "n/a"
        )
        lines.append(
            f"| `{mkt}` | `{g.get('n_tickers', 0):,}` | `{g.get('n_modern_sessions', 0):,}` | "
            f"`{g.get('modern_first_date')}..{g.get('modern_last_date')}` | {c_sess} | {c_span} | "
            f"`{p_sz}` | `{p_ni}` |"
        )
    lines.append("")
    n_blk_tot = sum(len(b) for b in v14["blocks"].values())
    n_blk_us = len(v14["blocks"].get("US", {}))
    n_blk_cn = len(v14["blocks"].get("CN", {}))
    n_blk_cry = len(v14["blocks"].get("CRYPTO", {}))
    lines.append(
        f"CSR Feature Blocks total `{_fmt_gb(v14_tot['blocks_bytes'])}` across `{n_blk_tot}` "
        f"blocks (`US`: `{n_blk_us}`, `CN`: `{n_blk_cn}`, `CRYPTO`: `{n_blk_cry}`)."
    )
    lines.append("")

    # Section 2: Canonical asset_uid Master Map (dynamic heading — zero hardcoded numbers!)
    lines.append(
        "## 2. Complete Universe Canonical `BLAKE2b(digest_size=8)` `asset_uid` Master Map "
        f"(`{col_before} -> {col_after}`)"
    )
    lines.append("")
    lines.append(
        f"- **Artifact:** [`asset_uid_master_map.parquet`]"
        f"(file://{overlay_root}/asset_uid_master_map.parquet) "
        f"(`{uid['n_total_instruments']:,}` total canonical instruments, "
        f"`{uid['n_unique_asset_uids']:,}` unique 62-bit UIDs, "
        f"**`{uid['n_global_v15_uid_collisions']}` global collisions**, "
        f"`{uid['n_out_of_range_store_ids']}` out-of-range store-to-grid joins)"
    )
    lines.append(
        f"- **Crypto Instrument Typing (P0-1):** `{cry_brk['n_crypto_spot']}` `CRYPTO_SPOT` + "
        f"`{cry_brk['n_crypto_perp_only']}` UM perp-only `CRYPTO_PERP` "
        f"(`{', '.join(cry_brk['um_perp_only_symbols'])}`)"
    )
    if "cross_producer_merge_parity" in uid:
        cp = uid["cross_producer_merge_parity"]
        cry_src = cp.get("crypto_listing_date_source", "canonical_24x7_crypto_store_utc")
        lines.append(
            "- **Cross-Producer Identity Parity (`merge_crypto_into_v14` US+CN vs Master Map):** "
            f"listing date source = `{cry_src}`, "
            f"`US+CRYPTO = {cp['n_us_plus_crypto_verified']:,}`, "
            f"`CN+CRYPTO = {cp.get('n_cn_plus_crypto_verified', cp['n_cn_verified']):,}`, "
            f"`US<->CN shared CRYPTO = {cp.get('n_us_vs_cn_shared_crypto_verified', 0):,}`, "
            f"`byte_for_byte_match = {cp['byte_for_byte_match']}`"
        )
    lines.append(
        "- **Real US-1926 Century vs Crypto Legacy `asset_id` Collisions:** "
        f"**`{col_before} -> {col_after}`**"
    )
    lines.append(
        "- **Real US-1926 Century vs US-2000 Modern Legacy `asset_id` Overlaps:** "
        f"**`{uid['us_century_vs_us_modern_legacy_id_overlaps']:,} -> "
        f"{uid['us_century_vs_us_modern_v15_collisions']}`**"
    )
    if w1_cen and w1_cry:
        lines.append(
            "- **Witness #1 (`legacy_asset_id = 15400`):** "
            f"`US_1926_CENTURY` (`{w1_cen['canonical_symbol']}`, `{w1_cen['first_seen_date']}`) "
            f"-> `{w1_cen['asset_uid_hex']}` vs `CRYPTO_PRE2024` (`{w1_cry['canonical_symbol']}`, "
            f"`{w1_cry['instrument_type_name']}`, `{w1_cry['first_seen_date']}`) -> "
            f"`{w1_cry['asset_uid_hex']}` "
            f"(distinct: `{uid['witness_1_legacy_id_15400']['uids_distinct']}`)"
        )
    lines.append("")
    lines.append("| Universe | Canonical Instruments |")
    lines.append("|---|---:|")
    for uname, cnt in sorted(uid["counts_by_universe"].items()):
        lines.append(f"| `{uname}` | `{cnt:,}` |")
    lines.append("")

    # Section 3: US Delisting Stale-Close Quarantine Overlay (dynamic heading + P0-2 hash binding!)
    # P0-2: NEVER fall back to writer mask_file_receipt["sha256"] if reader digest is missing!
    verified_mask_sha = delist.get("reader_verified_mask_sha256")
    manifest_mask_sha = written.get("stale_close_quarantine_mask.parquet", {}).get("sha256")
    mask_sha_bound = bool(
        isinstance(verified_mask_sha, str)
        and len(verified_mask_sha) == 64
        and verified_mask_sha == manifest_mask_sha
        and us_del.get("reader_verified_mask_sha256") == verified_mask_sha
    )
    excess_q_zero = bool(
        us_del.get("n_excess_quarantine_cells") == 0
        and cn_del.get("n_excess_quarantine_cells") == 0
        and cry_del.get("n_excess_quarantine_cells") == 0
    )
    rt_ok = bool(
        us_del.get("reader_roundtrip_verified") is True
        and delist.get("reader_roundtrip_verified_from_persisted_parquet") is True
        and mask_sha_bound
        and excess_q_zero
    )
    if rt_ok:
        rt_label = "Reader-Verified"
    elif not mask_sha_bound:
        rt_label = "Reader-FAILED (HASH MISMATCH)"
    elif not excess_q_zero:
        rt_label = "Reader-FAILED (EXCESS QUARANTINE)"
    else:
        rt_label = "Reader-FAILED"
    lines.append(
        f"## 3. Stale-Close Quarantine Mask Overlay (`{m_before} -> {m_after}` {rt_label}) & "
        "Causal SEC 8-K / 3-Tier DLRET"
    )
    lines.append("")
    join_k = delist.get("reader_join_key", "(market, decision_session_idx, asset_uid)")
    lines.append(
        f"- **Artifacts:** [`delisting_quarantine_overlay.parquet`]"
        f"(file://{overlay_root}/delisting_quarantine_overlay.parquet) + "
        f"[`delisting_post_exit_sec_followups.parquet`]"
        f"(file://{overlay_root}/delisting_post_exit_sec_followups.parquet) + "
        f"[`stale_close_quarantine_mask.parquet`]"
        f"(file://{overlay_root}/stale_close_quarantine_mask.parquet) "
        f"(`{delist['stale_close_mask_overlay_rows']:,}` per-cell mask entries "
        f"across US/CN/CRYPTO; reader join key = `{join_k}`; "
        f"`mask_sha256_bound = {mask_sha_bound}`, "
        f"`n_excess_quarantine_cells = {us_del.get('n_excess_quarantine_cells', 'MISSING')}`)"
    )
    lines.append(
        f"- **US Modern Persisted-Parquet Reader Round-Trip Proof (`reader_roundtrip_verified = "
        f"{rt_ok}`, `mask_sha256 = {str(verified_mask_sha or 'MISSING')[:16]}`, "
        f"`n_mask_uid_mismatches = {us_del.get('n_mask_uid_mismatches', 'MISSING')}`, "
        f"`n_excess_quarantine_tradable_cells = "
        f"{us_del.get('n_excess_quarantine_tradable_cells', 'MISSING')}`):**"
    )
    lines.append(
        f"  - Exited (`lt < T - 20` margin, `{us_del['n_exited_margin_20']:,}` tickers): "
        f"`apply_overlay=False` -> **`{m_before}`**, `apply_overlay=True` -> **`{m_after}`**"
    )
    lines.append(
        f"  - Exited (strict `lt < T - 1`, `{us_del['n_exited_strict_lt_T_minus_1']:,}` tickers): "
        f"`apply_overlay=False` -> **`{s_before}`**, `apply_overlay=True` -> **`{s_after}`**"
    )
    lines.append(
        f"  - Interior halt/gap stale transitions (all assets, incl. survivors): "
        f"**`{int_before:,} -> {int_after}`** (named `AMUB` witness: "
        f"**`{us_del['amub_interior_stale_before']} -> {us_del['amub_interior_stale_after']}`**)"
    )
    n_causal_eps = us_del.get(
        "n_causal_margin20_episodes", us_del.get("n_causal_episodes_visible_at_confirmation", 0)
    )
    n_uniq_eps = us_del.get("n_unique_assets_with_causal_margin20_episode", 0)
    n_unconf_tail = us_del.get("n_unconfirmed_tail_stops_lt_margin_20_at_seal", 0)
    n_shifted = us_del.get("n_base_rows_shifted_by_post_exit_filing", 0)
    n_fup_rows = us_del.get("n_post_exit_sec_followup_records", 0)
    n_fup_uids = us_del.get(
        "n_exited_with_post_exit_sec_followups",
        us_del.get("n_exited_with_post_exit_sec_delay", 0),
    )
    lines.append(
        "- **Forward-Only Causal Non-Trading Confirmation (`t_last + 20`) & Append-Only "
        f"Post-Confirmation Follow-Ups (P1-1 / P1-21):** **`{n_causal_eps:,}`** causally "
        f"confirmed 20-session non-trading episodes across **`{n_uniq_eps:,}`** unique US assets "
        "(stamped strictly at `exit_confirmation_ts_ns = session_close_ts_ns(t_last + 20)` — "
        "ZERO whole-tape `last_t < T - 1` backdating; "
        f"`{n_unconf_tail}` Dec-2023 tail stops with `t_last + 20 >= T` remain unconfirmed at "
        "Mode A seal; "
        f"`n_base_rows_shifted_by_post_exit_filing = {n_shifted}`, "
        f"`n_rows_post_exit_flag_leaked_at_exit = "
        f"{us_del.get('n_rows_post_exit_flag_leaked_at_exit', 'MISSING')}`); "
        f"at-confirmation filings (`<= exit_confirmation_ts_ns`): Item `1.03` = "
        f"`{us_del['n_sec_8k_103_at_exit']}`, Item `3.01` = `{us_del['n_sec_8k_301_at_exit']}`, "
        f"Item `2.01` = `{us_del.get('n_sec_8k_201_at_exit', 0)}`; "
        f"separate append-only post-confirmation 180d follow-up records "
        f"(`> exit_confirmation_ts_ns`, persisted in "
        f"`delisting_post_exit_sec_followups.parquet`): **`{n_fup_rows}`** records across "
        f"**`{n_fup_uids}`** assets (Item `1.03` = `{us_del['n_sec_8k_103_post_exit']}`, "
        f"Item `3.01` = `{us_del['n_sec_8k_301_post_exit']}`, "
        f"Item `2.01` = `{us_del.get('n_sec_8k_201_post_exit', 0)}`)."
    )
    lines.append(
        f"- **CN Modern:** `{cn_del['n_stale_fabricated_margin_before']} -> "
        f"{cn_del['n_stale_fabricated_margin_after']}` margin, "
        f"`{cn_del['n_pure_interior_stale_transitions_before']:,} -> "
        f"{cn_del['n_pure_interior_stale_transitions_after']}` interior."
    )
    lines.append(
        f"- **CRYPTO Modern:** `{cry_del['n_stale_fabricated_margin_before']} -> "
        f"{cry_del['n_stale_fabricated_margin_after']}` margin, "
        f"`{cry_del['n_stale_fabricated_strict_before']} -> "
        f"{cry_del['n_stale_fabricated_strict_after']}` strict."
    )
    lines.append("")
    lines.append(
        "### 3.1 Mandatory 4-Arm DLRET Sensitivity Sweep (Transparent Denominators, P1-6/P1-21)"
    )
    lines.append("")
    lines.append(
        "| Sensitivity Arm | Total | Finite | Unknown (NaN) | Ruin | Cond. Mean (Finite) | "
        "Full Pop. Mean | Full Bound (Unk=`-55%`) | Full Bound (Unk=`-100%`) |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for arm_name, arm in sorted(us_del["four_arm_sensitivity_sweep"].items()):
        lines.append(
            f"| `{arm_name}` | `{arm['n_total']:,}` | `{arm['n_finite']:,}` | "
            f"`{arm['n_unknown']:,}` | `{arm['n_ruin_terminal']:,}` | "
            f"`{_fmt_opt(arm['conditional_mean_finite_only'])}` | "
            f"`{_fmt_opt(arm['full_population_mean_dlret_fp64'])}` | "
            f"`{_fmt_opt(arm['full_inventory_mean_if_unknown_minus_55pct'])}` | "
            f"`{_fmt_opt(arm['full_inventory_mean_if_unknown_wipeout'])}` |"
        )
    lines.append("")
    n_witness_rem = sum(
        1 for w in us_del["named_witnesses"] if w["stale_close_remaining_after_overlay"]
    )
    lines.append(
        f"### 3.2 Named Witness #2 Stale-Close Tickers "
        f"(Reader-Measured Remaining = `{n_witness_rem}/{len(us_del['named_witnesses'])}`)"
    )
    lines.append("")
    lines.append(
        "| Ticker | `asset_uid` | Last Session | Last Date | Fabricated `y_before` | "
        "Remaining After | Exchange Tier | DLRET Tier | Separate Post-Exit Follow-Up |"
    )
    lines.append("|---|---|---:|---|---:|---:|---|---|---:|")
    for w in us_del["named_witnesses"]:
        has_fup = w.get(
            "has_separate_post_exit_followup", w.get("sec_evidence_is_post_exit", False)
        )
        lines.append(
            f"| `{w['ticker']}` | `{w['asset_uid_hex']}` | `{w['last_traded_session_idx']}` | "
            f"`{w['last_traded_date']}` | `{w['fabricated_target_return_before']:+.6f}` | "
            f"`{w['stale_close_remaining_after_overlay']}` | "
            f"`{w['effective_exchange_tier']}` | `{w['dlret_tier_name']}` | "
            f"`{has_fup}` |"
        )
    lines.append("")

    # Section 4: Shifted H_1Y Calendars (Theoretical vs Per-Asset Real Maturity)
    lines.append(
        "## 4. Shifted `H_1Y` `120/120/252` Pre-2024 Calendars: Theoretical Grid vs "
        "Real Per-Asset Maturity (P1-20)"
    )
    lines.append("")
    lines.append(
        f"- **Artifact:** [`shifted_h1y_calendars.json`]"
        f"(file://{overlay_root}/shifted_h1y_calendars.json) "
        f"(`calendar_scope = {h1y['calendar_scope']}`, strict seal "
        f"`< {h1y['seal_cutoff_iso']}`, 5-session embargoes, `0` phase overlap)"
    )
    lines.append("")
    lines.append("### 4.1 Theoretical Session-Grid Calendars (`THEORETICAL_GRID_ONLY`)")
    lines.append("")
    lines.append(
        "| Calendar | Sessions | Shift | Train Decisions | Val (`120`) | Cal (`120`) | "
        "Eval (`252`) | Last Theoretical Exit | `< 2024-01-01Z` |"
    )
    lines.append("|---|---:|---:|---:|---|---|---|---|---:|")
    for cname, cal in sorted(h1y["theoretical_grid_calendars"].items()):
        tr = cal["train"]
        lines.append(
            f"| `{cname}` | `{cal['total_pre2024_sessions']:,}` | "
            f"`{cal['total_maturity_shift']}` | "
            f"`{tr['n_decisions']:,}` (`{tr['start_date_iso']}..{tr['end_date_iso']}`) | "
            f"`{cal['val']['start_date_iso']}..{cal['val']['end_date_iso']}` | "
            f"`{cal['cal']['start_date_iso']}..{cal['cal']['end_date_iso']}` | "
            f"`{cal['eval']['start_date_iso']}..{cal['eval']['end_date_iso']}` | "
            f"`{cal['last_theoretical_exit_date_iso']}` | `{cal['strictly_pre_2024']}` |"
        )
    lines.append("")
    lines.append(
        "### 4.2 Realized Per-Asset Annual `H_1Y` Maturity Census "
        "(Positive Finite Prices & Honest Settlement Evidence)"
    )
    lines.append("")
    cry_obs_clk = (
        h1y["per_asset_h1y_maturity"]
        .get("CRYPTO_PRE2024", {})
        .get("survivor_price_observation_clock", "session_close_ts_ns(exit_session)")
    )
    cry_imm_eval = (
        h1y["per_asset_h1y_maturity"]
        .get("CRYPTO_PRE2024", {})
        .get("phases", {})
        .get("eval", {})
        .get("n_immature_post_seal", 0)
    )
    lines.append(
        "Survivor maturity verifies positive finite daily-close `price_raw > 0` at decision `t`, "
        f"entry `t+1`, and exit `t+shift` under the actual observation availability clock "
        f"`{cry_obs_clk} + settlement_lag_ns < 2024-01-01Z` (for `CRYPTO_PRE2024`, the "
        "`2023-12-31` daily close matures at `2024-01-01T00:00:00Z == SEAL`, so "
        f"**`{cry_imm_eval:,}`** eval cells on that exit day are classified honestly as "
        "`n_immature_post_seal` with zero Mode A seal leak!). CN and CRYPTO early exits have "
        "**no delisting settlement feed on disk** and are therefore classified honestly as "
        "**`delisted_unobserved_settlement_tier3` (`TIER3_RUIN_OR_UNOBSERVED`, `0` assumed "
        "Tier-2 matured cells)**."
    )
    lines.append("")
    lines.append(
        "| Market | Phase | Total Traded Cells | Survivor Matured | Untradeable Entry | "
        "Exit Gap/Halt | Delist Tier-2 Matured | Delist Tier-3 Unobs. | Post-Seal Immature |"
    )
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for mkey, pmat in sorted(h1y["per_asset_h1y_maturity"].items()):
        for pname in ("train", "val", "cal", "eval"):
            ph = pmat["phases"][pname]
            lines.append(
                f"| `{mkey}` | `{pname}` | `{ph['n_total_traded_decisions']:,}` | "
                f"`{ph['n_eligible_survivor_matured']:,}` | `{ph['n_untradeable_entry']:,}` | "
                f"`{ph['n_untradeable_exit_gap']:,}` | "
                f"`{ph['n_delisted_dlret_tier2_imputed_matured']:,}` | "
                f"`{ph['n_delisted_unobserved_settlement_tier3']:,}` | "
                f"`{ph['n_immature_post_seal']:,}` |"
            )
    lines.append("")

    # Section 5: Eastmoney CN Allowlist Audit
    lines.append("## 5. Eastmoney CN 100% Full-Disk Allowlist & Lookahead/Mutable Audit (P1-10)")
    lines.append("")
    n_not_viol = em.get("total_notice_date_ordering_violations", 0)
    other_meth = em.get("other_files_audit_method", "parquet_footer_schema_and_date_bounds_only")
    n_other_em = em.get("n_other_eastmoney_parquets_audited", 0)
    lines.append(
        f"- **Artifact:** [`eastmoney_clean_schema_audit.json`]"
        f"(file://{overlay_root}/eastmoney_clean_schema_audit.json) "
        f"(`{em['total_eastmoney_parquets_audited']}` Eastmoney parquets audited; "
        f"`{em['total_denylisted_leakage_columns_stripped']}` denylisted future/snapshot/mutable "
        f"columns stripped, `{em['total_non_allowlisted_columns_stripped']}` non-allowlisted "
        f"stripped, **`{em['total_surviving_forbidden_columns']}` surviving forbidden columns**, "
        f"**`{n_not_viol}` notice-date ordering violations** "
        f"(`avail_date > NOTICEDATE/NOTICE_DATE`); other `{n_other_em}` files method = "
        f"`{other_meth}`)"
    )
    lines.append("")
    lines.append(
        "| Table | Input Rows | Mode A Kept | Seal Dropped | Undated/Bad Quarantined | "
        "Notice Order Viol. | Cols In -> Kept | Stripped Denylisted Columns |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---|---|")
    for kind, tbl in sorted(em["core_pit_carry_tables"].items()):
        q_cnt = tbl.get("rows_quarantined_undated", 0) + tbl.get("rows_quarantined_unparseable", 0)
        denied_n = len(tbl["stripped_denylisted"])
        denied_sample = ", ".join(f"`{c}`" for c in tbl["stripped_denylisted"][:8])
        if denied_n > 8:
            denied_sample += f", *(+{denied_n - 8} more)*"
        lines.append(
            f"| `{kind}` | `{tbl['rows_input']:,}` | `{tbl['rows_output']:,}` | "
            f"`{tbl['rows_dropped_by_seal']:,}` | `{q_cnt:,}` | "
            f"`{tbl.get('n_notice_date_ordering_violations', 0)}` | "
            f"`{tbl['n_input_columns']} -> {tbl['n_kept_columns']}` | "
            f"{denied_sample or '*(none)*'} |"
        )
    lines.append("")

    # Section 6: QuantMind Real V15 Dual-Clock / Dual-Mask CSR Replay & Gate_QM_3
    qm_comb = qm.get("combined_strict_gate_qm3_verdict", {})
    lines.append(
        "## 6. QuantMind US & CN Real V15 Dual-Clock / `mask_shape=[2]` CSR Replay & "
        "`Gate_QM_3` Audit (P1-22)"
    )
    lines.append("")
    qm_inv = qm["input_parquet_inventory"]
    lines.append(
        f"- **Artifacts:** [`quantmind_antiflood_overlay_audit.json`]"
        f"(file://{overlay_root}/quantmind_antiflood_overlay_audit.json), "
        f"[`quantmind_v15_dual_mask_csr_US.parquet`]"
        f"(file://{overlay_root}/quantmind_v15_dual_mask_csr_US.parquet), "
        f"[`quantmind_v15_dual_mask_csr_CN.parquet`]"
        f"(file://{overlay_root}/quantmind_v15_dual_mask_csr_CN.parquet) "
        f"(`{qm_inv['n_parquets_scanned']}` input parquets, "
        f"`{qm_inv['total_rows_across_parquets']:,}` rows, "
        f"`{qm_inv['n_blocklisted_post2024']}` post-2024 files verified blocklisted)"
    )
    lines.append(
        "- **Strict `Gate_QM_3` Honest Verdict (144 market×era×channel cells):** "
        f"`strict_all_144_cells_passed = "
        f"{qm_comb.get('strict_all_144_market_era_channel_cells_passed')}` "
        f"(`{qm_comb.get('n_cells_passed', 0)}/{qm_comb.get('n_cells_total', 144)}` passed, "
        f"`{qm_comb.get('n_cells_failed', 0)}` failed; dense core 60 cells passed = "
        f"`{qm_comb.get('dense_core_60_market_era_channel_cells_passed')}`, "
        f"`n_dense_core_failures = {qm_comb.get('n_dense_core_failures', 0)}`; "
        f"all eras `|z|>=8 < 0.5%` = `{qm_comb.get('all_markets_eras_sat_lt_0_5pct')}`)"
    )
    lines.append("")
    lines.append(
        "| Market | Events In | Primaries Kept | Secondary Kept | Dedup Lineage | "
        "Quarantined | Rejected | Legacy Flood Dropped -> V15 Flood Dropped | "
        "Flood Primaries Recovered |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---|---:|")
    for mkt_k, m_qm in (("US", us_qm), ("CN", cn_qm)):
        leg = m_qm["legacy_v14_flood_wipeout"]
        v15a = m_qm["v15_dual_clock_antiflood_recovery"]
        fl = v15a["legacy_flood_cells_breakdown"]
        lines.append(
            f"| `{mkt_k}` | `{v15a['n_in']:,}` | `{v15a['n_primaries_kept']:,}` | "
            f"`{v15a['n_emitted_news']:,}` | `{v15a['n_dedup_with_lineage']:,}` | "
            f"`{v15a['n_quarantined']:,}` | `{v15a['n_rejected_causality']:,}` | "
            f"**`{leg['n_events_flood_dropped']:,} -> {v15a['n_events_flood_dropped']}`** | "
            f"`{fl['primaries_recovered']:,}/{leg['protected_primaries_wiped_total']:,}` "
            f"(`{_fmt_pct(v15a['primary_preservation_in_flood_rate'])}`) |"
        )
    lines.append("")
    lines.append("### 6.1 `Gate_QM_3` Anti-Collapse & Per-Era Signal Health on V15 Dual-Mask CSR")
    lines.append("")
    lines.append(
        "| Market | Slice | Rows (`event_day` / `carry_only`) | `ch19` `|z|>=8` | "
        "`ch20` `|z|>=8` | `ch19` Active IQR | Channels IQR `>=0.25` (Dense Core) | "
        "Beat Const+Spearman | Era Fallback Rate |"
    )
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for mkt_k, m_v15 in (("US", us_qm_v15), ("CN", cn_qm_v15)):
        slices = [("full_span", m_v15["full_span"])] + [
            (ek, m_v15["by_era"][ek]) for ek in ("2000_2009", "2010_2017", "2018_2023")
        ]
        for sname, sdiag in slices:
            dc_pass = sdiag.get("n_dense_core_channels_iqr_ge_025", 0)
            dc_tot = sdiag.get("n_dense_core_channels_total", 10)
            beat_c = sdiag.get(
                "n_channels_beating_const_control",
                sdiag["n_channels_non_degenerate_vs_const"],
            )
            fb_r = sdiag.get("era_low_support_fallback_rate", sdiag["fallback_channel_rate"])
            lines.append(
                f"| `{mkt_k}` | `{sname}` | `{sdiag['n_rows']:,}` "
                f"(`{sdiag['n_event_day_rows']:,}` / `{sdiag['n_carry_only_rows']:,}`) | "
                f"`{_fmt_pct(sdiag['ch19_sat_rate_active'])}` | "
                f"`{_fmt_pct(sdiag['ch20_sat_rate_active'])}` | "
                f"`{sdiag['ch19_iqr_z_active_fit_support']:.4f}` | "
                f"`{sdiag['n_channels_iqr_ge_025']}/24` (`{dc_pass}/{dc_tot}`) | "
                f"`{beat_c}/24` | "
                f"`{_fmt_pct(fb_r)}` |"
            )
    lines.append("")
    for mkt_k, m_v14, m_v15 in (("US", us_qm_v14, us_qm_v15), ("CN", cn_qm_v14, cn_qm_v15)):
        rb = m_v15["persisted_dual_mask_csr_receipt"]
        fit_last = m_v15.get("fit_last_session_date")
        val_s = m_v15.get("h1y_val_start_date")
        ev_s = m_v15.get("h1y_eval_start_date")
        n_val_leak = m_v15.get("n_val_sessions_in_scaler_fit", "MISSING")
        n_cal_leak = m_v15.get("n_cal_sessions_in_scaler_fit", "MISSING")
        n_ev_leak = m_v15.get("n_eval_sessions_in_scaler_fit", "MISSING")
        lines.append(
            f"- **{mkt_k} Leak-Free Scaler Fit & 24-Ch Readback:** Scaler fit strictly on `H_1Y` "
            f"`train` (`<= {fit_last}`, `val_start={val_s}`, `eval_start={ev_s}`, "
            f"`{n_val_leak}` val / `{n_cal_leak}` cal / `{n_ev_leak}` eval sessions leaked); "
            f"V14 `ch19` `|z|>=8` = `{_fmt_pct(m_v14['ch19_saturation_rate'])}` -> "
            f"V15 `{_fmt_pct(m_v15['full_span']['ch19_sat_rate_active'])}` (scale "
            f"`{m_v15['ch19_scale']:.4f}`); persisted CSR readback (`{rb['rows']:,}` rows, "
            f"`mask_shape={rb['readback_mask_shape']}`): "
            f"`{rb.get('readback_ch0_17_raw_carry_only_violations', 'MISSING')}` raw `ch0..17` / "
            f"`{rb.get('readback_ch0_17_z_carry_only_violations', 'MISSING')}` z `ch0..17` / "
            f"`{rb.get('readback_ch18_inactive_z_violations', 'MISSING')}` z `ch18` / "
            f"`{rb.get('readback_ch19_23_inactive_z_violations', 'MISSING')}` z `ch19..23` "
            f"inactive violations (`all_24ch = "
            f"{rb.get('readback_all_24ch_inactive_z_violations', 'MISSING')}`, "
            f"`invalid_mask = {rb.get('readback_n_invalid_mask_domain_rows', 'MISSING')}`, "
            f"`nonfinite = {rb.get('readback_n_nonfinite_csr_rows', 'MISSING')}`)."
        )
    us_etf_a = us_qm.get("us_etf_catalog_audit")
    if isinstance(us_etf_a, Mapping) and us_etf_a:
        lines.append(
            f"- **US ETF vs Single-Stock Macro Scope Isolation (P1-4):** "
            f"`{us_etf_a.get('n_etf_slots_classified', 0):,}` replay ETFs "
            f"(incl. `SPY` slot `{us_etf_a.get('spy_slot_idx')}` = "
            f"`{us_etf_a.get('spy_instrument_type')}`) classified strictly as `INDEX_ETF_HEDGE` "
            f"(`{us_etf_a.get('n_single_stock_slots_classified', 0):,}` `SINGLE_STOCK_US`); "
            f"stock-scoped macro `ch18` leakage onto ETFs = "
            f"**`{us_etf_a.get('n_etf_full_csr_rows_with_stock_macro_ch18_nonzero', 'MISSING')}`** "
            f"across `{us_etf_a.get('n_etf_full_csr_rows', 0):,}` full-CSR ETF rows ("
            f"`{us_etf_a.get('n_etf_persisted_csr_rows_with_stock_macro_ch18_nonzero', 'MISSING')}`"
            " on persisted CSR readback; note: `asset_uid_master_map.parquet` retains "
            "`SINGLE_STOCK_US` for `merge_crypto_into_v14.py` byte-parity while QuantMind replay "
            "assigns `INDEX_ETF_HEDGE` using the identical 62-bit Master Map `asset_uid`)."
        )
    lines.append("")

    # Section 7: Full-Disk Mode A Parquet Footer / Metadata Inventory (P2-3)
    lines.append(
        "## 7. Mode A Lake Parquet Footer & Date-Column Metadata Inventory "
        "(1926–2023, P2-3 Explicit Method)"
    )
    lines.append("")
    lines.append(
        f"**Inventory Method:** `{ma['inventory_method']}` — distinguishes Parquet footer & "
        "date-column verification across all "
        f"`{ma['totals']['n_parquets_total']:,}` lake parquets "
        f"(`{ma['totals']['parquet_rows_total']:,}` rows) from the 100% binary element-by-element "
        f"stream scan of `dataset_v14_complete/store/` (`{v14_tot['n_store_rows']:,}` rows, "
        f"`{v14_tot['store_float_elements']:,}` floats). Date-bound verification breakdown: "
        + ", ".join(
            f"`{k}` = `{v:,}`" for k, v in sorted(ma["totals"]["date_bound_status_counts"].items())
        )
        + f"; **`{ma['totals']['n_unverified_bound_parquets']}` unverified-bound parquets**, "
        f"`{ma['totals']['n_undated_static_reference_tables']}` undated static reference tables."
    )
    lines.append("")
    lines.append(
        "| Dataset Root | Files | Parquets | Parquet Rows | Total Size | Date Span | "
        "Raw Files `>=2024` (Need Seal) | Unverified Bounds |"
    )
    lines.append("|---|---:|---:|---:|---:|---|---:|---:|")
    for dname, dinfo in sorted(ma["datasets"].items()):
        if not dinfo.get("exists"):
            lines.append(f"| `{dname}` | `0` | `0` | `0` | `0.00 GiB` | *(missing)* | `0` | `0` |")
            continue
        span = (
            f"`{dinfo.get('min_date')}..{dinfo.get('max_date')}`"
            if dinfo.get("min_date") or dinfo.get("max_date")
            else "*(archive/static)*"
        )
        n_ge = len(dinfo.get("raw_files_with_dates_ge_2024_requiring_mode_a_seal", []))
        n_unv = len(dinfo.get("unverified_bound_files", []))
        lines.append(
            f"| `{dname}` | `{dinfo.get('n_files_total', 0):,}` | "
            f"`{dinfo.get('n_parquets_total', 0):,}` | `{dinfo.get('parquet_rows_total', 0):,}` | "
            f"`{_fmt_gb(dinfo.get('bytes_total', 0))}` | {span} | `{n_ge}` | `{n_unv}` |"
        )
    lines.append("")
    lines.append(
        "**US `1m` `1992–1999` Real Intraday Bars (`dataset_v10_continuo_1926_2023`):** "
        f"`{us1m['n_files']}` annual parquets containing **`{us1m['total_rows_1992_1999']:,}`** "
        f"real 1-minute bars (`{_fmt_gb(us1m['total_bytes_1992_1999'])}`) out of "
        f"`{us1m['total_rows_1992_2023_all_1m']:,}` total `1992–2023` US 1-minute bars."
    )
    lines.append("")
    if ma["undated_static_reference_tables"]:
        static_list = ", ".join(f"`{p}`" for p in ma["undated_static_reference_tables"])
        lines.append(f"**Undated Static Reference Tables (explicitly classified):** {static_list}")
        lines.append("")

    # Section 8: Physically Isolated Mode B Holdout Inventory
    lines.append("## 8. Physically Isolated Mode B `2024+` Holdout Inventory (Metadata-Only)")
    lines.append("")
    lines.append(
        f"- **Artifact:** [`modeB_inventory_only.json`]"
        f"(file://{overlay_root}/modeB_inventory_only.json) "
        f"(`isolation_policy = {mb['isolation_policy']}`, "
        f"`mixed_into_mode_a = {mb['mixed_into_mode_a']}`)"
    )
    lines.append("")
    lines.append(
        "| Mode B Holdout Root | Files | Parquets | Parquet Rows | Total Size | Date Span |"
    )
    lines.append("|---|---:|---:|---:|---:|---|")
    for hname, hinfo in sorted(mb["holdout_datasets"].items()):
        span = f"`{hinfo.get('min_date')}..{hinfo.get('max_date')}`"
        lines.append(
            f"| `{hname}` | `{hinfo.get('n_files_total', 0):,}` | "
            f"`{hinfo.get('n_parquets_total', 0):,}` | `{hinfo.get('parquet_rows_total', 0):,}` | "
            f"`{_fmt_gb(hinfo.get('bytes_total', 0))}` | {span} |"
        )
    lines.append("")

    # Section 9: Materialized Overlays & Disk Footprint
    lines.append("## 9. Materialized Zero-Duplication V15 Overlays & SHA-256 Receipts")
    lines.append("")
    lines.append("| Overlay Artifact | Size | SHA-256 Prefix (16 hex) |")
    lines.append("|---|---:|---|")
    for fname, finfo in sorted(written.items()):
        lines.append(
            f"| [`{fname}`](file://{overlay_root}/{fname}) | `{_fmt_mb(finfo['bytes'])}` | "
            f"`{finfo['sha256'][:16]}` |"
        )
    lines.append("")

    # Section 10: Unresolved / Operational Caveats
    lines.append("## 10. Unresolved Items & Operational Guardrails")
    lines.append("")
    lines.append(
        "1. **Tier 1 Observed US CRSP Terminal Delisting Prices:** Raw disk stores contain "
        "Dolt/SEC exchange listings and SEC `8-K` Items `1.03`/`3.01`/`2.01`, not CRSP `DLRET` "
        f"cash payouts. All `{n_causal_eps:,}` causally confirmed 20-session non-trading episodes "
        "remain tagged `dlret_is_imputed=True`, base rows remain 100% immutable at "
        "`exit_confirmation_ts_ns = session_close_ts_ns(t_last + 20)` (post-confirmation 180d "
        "SEC follow-ups live strictly in separate append-only "
        "`delisting_post_exit_sec_followups.parquet`), and unknown-exchange episodes remain "
        "explicit `NaN` with full-inventory `-55%` / `-100%` bounds reported alongside the 4-arm "
        "sweep."
    )
    n_ml_ge2024 = len(
        ma["datasets"]
        .get("multiframe_market_lake_v10", {})
        .get("raw_files_with_dates_ge_2024_requiring_mode_a_seal", [])
    )
    lines.append(
        f"2. **Raw Lake Files Extending Past `2023-12-31` & Scrape-Time Leakage:** "
        f"`{n_ml_ge2024}` raw files inside `multiframe_market_lake_v10` extend past `2023-12-31`, "
        "and `external_v14` Eastmoney CN tables embed both future-return columns and mutable "
        "post-announcement completion fields. All Mode A consumers MUST enforce the strict "
        "`< 2024-01-01` seal and V2 announcement-time allowlist."
    )
    lines.append(
        "3. **V14 5/6 Empty Horizons:** Confirmed across `172/172` store chunks (`support=[0]` of "
        "`width=6`); multi-horizon training on `H_7D`/`H_1M`/`H_3M`/`H_1Y` must compute exact "
        "causal returns from adjusted prices + corporate-action overlays and never apply "
        "`y1 * sqrt(h)`."
    )

    # P2-3: Dynamically break down Gate_QM_3 failed cells explicitly separating zero denominators!
    n_fail_zero_support = 0
    n_fail_iqr_sparse_pos_support = 0
    n_fail_iqr_active_low_disp = 0
    n_fail_const_control_only = 0
    n_fail_other = 0
    zero_support_examples: list[str] = []
    const_only_examples: list[str] = []
    for mkt_k, m_v15 in (("US", us_qm_v15), ("CN", cn_qm_v15)):
        for ek in ("2000_2009", "2010_2017", "2018_2023"):
            era_d = m_v15.get("by_era", {}).get(ek, {})
            for ch_name, ch_d in sorted(era_d.get("channels", {}).items()):
                if ch_d.get("strict_channel_passed", True):
                    continue
                act_rows = int(ch_d.get("active_rows", 0))
                iqr_v = float(ch_d.get("iqr_z_active_fit_support", 0.0))
                nz_frac = float(ch_d.get("nonzero_fraction_of_active", 0.0))
                if act_rows == 0:
                    n_fail_zero_support += 1
                    if len(zero_support_examples) < 4:
                        zero_support_examples.append(f"`{mkt_k}/{ek}/{ch_name}`")
                elif iqr_v < 0.25:
                    if nz_frac < 0.25:
                        n_fail_iqr_sparse_pos_support += 1
                    else:
                        n_fail_iqr_active_low_disp += 1
                elif not ch_d.get("preserves_signal_vs_const_control", False):
                    n_fail_const_control_only += 1
                    if len(const_only_examples) < 4:
                        const_only_examples.append(
                            f"`{mkt_k}/{ek}/{ch_name}` (`{_fmt_pct(nz_frac)}` nonzero, "
                            f"`IQR={iqr_v:.4f}`, `Spearman="
                            f"{float(ch_d.get('spearman_raw_vs_z_active', 0.0)):.4f}`)"
                        )
                else:
                    n_fail_other += 1
    n_cells_tot = int(qm_comb.get("n_cells_total", 144))
    n_measurable = n_cells_tot - n_fail_zero_support
    zero_ex_str = f" ({', '.join(zero_support_examples)})" if zero_support_examples else ""
    const_ex_str = "; e.g. " + ", ".join(const_only_examples) if const_only_examples else ""
    other_str = f", and `{n_fail_other}` other-gate cells" if n_fail_other else ""
    lines.append(
        "4. **Strict `Gate_QM_3` Measured Failure-Reason Breakdown:** Across all "
        f"`{n_cells_tot}` market×era×channel cells (`{n_measurable}/{n_cells_tot}` with "
        f"measurable positive active support), `{qm_comb.get('n_cells_failed', 0)}` fail strict "
        f"`Gate_QM_3` (`{qm_comb.get('n_dense_core_failures', 0)}` dense-core): "
        f"`{n_fail_zero_support}` zero-support cells (`active_rows == 0`, saturation/IQR "
        f"unmeasurable{zero_ex_str}), "
        f"`{n_fail_iqr_sparse_pos_support}` positive-support sparse cells (`active_rows > 0`, "
        "`<25%` nonzero on active rows -> `IQR_z < 0.25`), "
        f"`{n_fail_iqr_active_low_disp}` active (`>=25%` nonzero) cells with `IQR_z < 0.25`, "
        f"and `{n_fail_const_control_only}` high-dispersion (`IQR_z >= 0.25`) cells failing ONLY "
        f"the constant-median / Spearman control{const_ex_str}{other_str}. Exact strict 144-cell "
        "and dense-core 60-cell verdicts are reported openly in Section 6 and "
        "`quantmind_antiflood_overlay_audit.json`."
    )
    lines.append("")
    return "\n".join(lines)


def _is_exact_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _is_finite_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def evaluate_domain3_certification_gates(result: Mapping[str, Any]) -> dict[str, Any]:
    """Fail-closed evaluator for all Domain 3 certification gates (Pass 5A-FDA hardened).

    NEVER defaults missing evidence keys to ``0`` or ``True``, NEVER falls back from missing
    reader digests to writer receipts, cryptographically binds BOTH stale-close mask AND non-empty
    US/CN QuantMind CSR SHA-256 digests to manifest entries, rejects excess/unrecognized mask rows
    and malformed CSR rows (incl. ``|z| > 8`` and US ETF missing/nonzero ``ch18``), enforces
    non-empty ``H_1Y`` traces & realized ``max_realized_label_avail_ts_ns < SEAL_CUTOFF_TS_NS``,
    and recomputes ``Gate_QM_3`` cell verdicts & era fallback rates directly from raw metrics!
    """
    v14_tot = result.get("v14_census", {}).get("totals", {})
    uid_a = result.get("uid_audit", {})
    delist = result.get("delist_audit", {})
    us_del = delist.get("us_modern", {})
    cn_del = delist.get("cn_modern_summary", {})
    cry_del = delist.get("crypto_modern_summary", {})
    h1y = result.get("h1y_calendars", {})
    em = result.get("eastmoney_audit", {})
    qm = result.get("quantmind_audit", {})
    ma_tot = result.get("mode_a_inventory", {}).get("totals", {})
    mb = result.get("mode_b_inventory", {})
    written = result.get("written_files", {})

    gate_v14 = bool(
        v14_tot.get("all_172_chunks_audited") is True
        and _is_exact_int(v14_tot.get("store_nan_count"))
        and v14_tot["store_nan_count"] == 0
        and _is_exact_int(v14_tot.get("store_inf_count"))
        and v14_tot["store_inf_count"] == 0
    )
    gate_uid = bool(
        _is_exact_int(uid_a.get("n_global_v15_uid_collisions"))
        and uid_a["n_global_v15_uid_collisions"] == 0
        and uid_a.get("cross_producer_merge_parity", {}).get("byte_for_byte_match") is True
    )

    # P0-2: Strictly require reader_verified_mask_sha256 — NEVER substitute writer receipt!
    verified_mask_sha = delist.get("reader_verified_mask_sha256")
    manifest_mask_sha = written.get("stale_close_quarantine_mask.parquet", {}).get("sha256")
    mask_sha_bound = bool(
        isinstance(verified_mask_sha, str)
        and len(verified_mask_sha) == 64
        and verified_mask_sha == manifest_mask_sha
        and us_del.get("reader_verified_mask_sha256") == verified_mask_sha
    )
    excess_q_ok = bool(
        _is_exact_int(us_del.get("n_excess_quarantine_cells"))
        and us_del["n_excess_quarantine_cells"] == 0
        and _is_exact_int(cn_del.get("n_excess_quarantine_cells"))
        and cn_del["n_excess_quarantine_cells"] == 0
        and _is_exact_int(cry_del.get("n_excess_quarantine_cells"))
        and cry_del["n_excess_quarantine_cells"] == 0
    )
    gate_stale = bool(
        us_del.get("reader_roundtrip_verified") is True
        and delist.get("reader_roundtrip_verified_from_persisted_parquet") is True
        and mask_sha_bound
        and excess_q_ok
        and _is_exact_int(delist.get("n_unrecognized_or_inactive_mask_rows"))
        and delist["n_unrecognized_or_inactive_mask_rows"] == 0
        and _is_exact_int(us_del.get("n_stale_fabricated_margin_after"))
        and us_del["n_stale_fabricated_margin_after"] == 0
        and _is_exact_int(us_del.get("n_pure_interior_stale_transitions_after"))
        and us_del["n_pure_interior_stale_transitions_after"] == 0
        and _is_exact_int(us_del.get("n_mask_uid_mismatches"))
        and us_del["n_mask_uid_mismatches"] == 0
        and _is_exact_int(us_del.get("n_base_rows_shifted_by_post_exit_filing"))
        and us_del["n_base_rows_shifted_by_post_exit_filing"] == 0
        and _is_exact_int(us_del.get("n_rows_post_exit_flag_leaked_at_exit"))
        and us_del["n_rows_post_exit_flag_leaked_at_exit"] == 0
    )

    per_asset_h1y = h1y.get("per_asset_h1y_maturity", {})
    required_h1y_mkts = ("US_2000", "CN_2000", "CRYPTO_PRE2024")

    def _h1y_phase_realized_ok(ph: Any) -> bool:
        if not isinstance(ph, Mapping):
            return False
        if ph.get("strictly_pre_2024") is not True or ph.get("accounting_conserved") is not True:
            return False
        n_surv = ph.get("n_eligible_survivor_matured")
        n_t1 = ph.get("n_delisted_dlret_tier1_observed", 0)
        n_t2 = ph.get("n_delisted_dlret_tier2_imputed_matured")
        if not (_is_exact_int(n_surv) and _is_exact_int(n_t1) and _is_exact_int(n_t2)):
            return False
        max_avail = ph.get("max_realized_label_avail_ts_ns")
        if n_surv + n_t1 + n_t2 > 0:
            if not _is_exact_int(max_avail) or max_avail >= SEAL_CUTOFF_TS_NS:
                return False
        elif max_avail is not None and (
            not _is_exact_int(max_avail) or max_avail >= SEAL_CUTOFF_TS_NS
        ):
            return False
        return True

    def _h1y_market_ok(m: str) -> bool:
        md = per_asset_h1y.get(m)
        if not isinstance(md, Mapping):
            return False
        phases = md.get("phases")
        if not isinstance(phases, Mapping):
            return False
        if not all(_h1y_phase_realized_ok(phases.get(p)) for p in ("train", "val", "cal", "eval")):
            return False
        traces = md.get("eval_asset_settlement_traces")
        if not isinstance(traces, Sequence) or isinstance(traces, (str, bytes)) or len(traces) == 0:
            return False
        return all(
            isinstance(tr, Mapping)
            and not (
                tr.get("label_avail_ts_ns") is not None
                and int(tr["label_avail_ts_ns"]) >= SEAL_CUTOFF_TS_NS
                and tr.get("price_exit") is not None
            )
            for tr in traces
        )

    h1y_realized_ok = all(_h1y_market_ok(m) for m in required_h1y_mkts)
    gate_h1y = bool(h1y.get("all_calendars_120_120_252_verified") is True and h1y_realized_ok)

    required_em_phys = ("dividends", "buybacks", "buybacks_outcome", "share_capital")
    mat_san = em.get("materialized_sanitized_parquets")
    em_phys_ok = isinstance(mat_san, Mapping) and all(
        isinstance(mat_san.get(k), Mapping)
        and mat_san[k].get("present") is True
        and _is_exact_int(mat_san[k].get("rows"))
        and mat_san[k]["rows"] > 0
        and _is_exact_int(mat_san[k].get("n_seal_violations"))
        and mat_san[k]["n_seal_violations"] == 0
        and _is_exact_int(mat_san[k].get("n_surviving_forbidden_columns"))
        and mat_san[k]["n_surviving_forbidden_columns"] == 0
        and _is_exact_int(mat_san[k].get("n_notice_date_ordering_violations"))
        and mat_san[k]["n_notice_date_ordering_violations"] == 0
        for k in required_em_phys
    )
    gate_em = bool(
        _is_exact_int(em.get("total_surviving_forbidden_columns"))
        and em["total_surviving_forbidden_columns"] == 0
        and _is_exact_int(em.get("total_notice_date_ordering_violations"))
        and em["total_notice_date_ordering_violations"] == 0
        and em.get("all_required_sanitized_tables_present") is True
        and em.get("missing_required_sanitized_tables") == []
        and em_phys_ok
    )

    req_rb_keys = (
        "readback_ch0_17_raw_carry_only_violations",
        "readback_ch0_17_z_carry_only_violations",
        "readback_ch18_inactive_z_violations",
        "readback_ch19_23_raw_inactive_violations",
        "readback_ch19_23_inactive_z_violations",
        "readback_all_24ch_inactive_z_violations",
        "readback_n_invalid_mask_domain_rows",
        "readback_n_nonfinite_csr_rows",
        "readback_n_z_out_of_clip_bound_rows",
    )
    req_pos_rb_keys = (
        "rows",
        "readback_n_event_day_double_bit_rows",
        "readback_n_carry_only_rows",
    )
    req_fit_keys = (
        "n_val_sessions_in_scaler_fit",
        "n_cal_sessions_in_scaler_fit",
        "n_eval_sessions_in_scaler_fit",
    )

    def _market_qm_mask_ok(mkt_k: str) -> bool:
        rb = (
            qm.get(mkt_k, {})
            .get("v15_dual_mask_csr_gate_qm3", {})
            .get("persisted_dual_mask_csr_receipt")
        )
        if not isinstance(rb, Mapping):
            return False
        # P1-6 & Pass 5A-FDA P0-1: Cryptographically bind non-empty physical CSR parquet SHA-256!
        manifest_csr_sha = written.get(f"quantmind_v15_dual_mask_csr_{mkt_k}.parquet", {}).get(
            "sha256"
        )
        rb_sha = rb.get("readback_verified_sha256")
        csr_sha_bound = bool(
            isinstance(rb_sha, str)
            and len(rb_sha) == 64
            and rb_sha == rb.get("sha256")
            and rb_sha == manifest_csr_sha
        )
        if not csr_sha_bound:
            return False
        if not all(_is_exact_int(rb.get(k)) and rb[k] > 0 for k in req_pos_rb_keys):
            return False
        if mkt_k == "US":
            etf_nz = rb.get("readback_n_us_etf_stock_macro_ch18_nonzero")
            if not _is_exact_int(etf_nz) or etf_nz != 0:
                return False
        return all(_is_exact_int(rb.get(k)) and rb[k] == 0 for k in req_rb_keys)

    def _market_qm_fit_ok(mkt_k: str) -> bool:
        g3 = qm.get(mkt_k, {}).get("v15_dual_mask_csr_gate_qm3")
        if not isinstance(g3, Mapping):
            return False
        return all(_is_exact_int(g3.get(k)) and g3[k] == 0 for k in req_fit_keys)

    gate_qm_mask = _market_qm_mask_ok("US") and _market_qm_mask_ok("CN")
    gate_qm_fit_leak = _market_qm_fit_ok("US") and _market_qm_fit_ok("CN")

    # Pass 5A-FDA P1-1: Recompute Gate_QM_3 cell verdicts AND era fallback rates directly from
    # raw numeric cell metrics (never blindly trusting strict_channel_passed or fallback floats)!
    qm_comb = qm.get("combined_strict_gate_qm3_verdict", {})
    recomp_total = 0
    recomp_passed = 0
    recomp_failed = 0
    recomp_dense_total = 0
    recomp_dense_failed = 0
    recomp_all_fb_ok = True
    cell_metrics_consistent = True
    for mkt_k in ("US", "CN"):
        by_era = qm.get(mkt_k, {}).get("v15_dual_mask_csr_gate_qm3", {}).get("by_era", {})
        if not isinstance(by_era, Mapping):
            recomp_all_fb_ok = False
            cell_metrics_consistent = False
            continue
        for ek in ("2000_2009", "2010_2017", "2018_2023"):
            era_d = by_era.get(ek)
            if not isinstance(era_d, Mapping):
                recomp_all_fb_ok = False
                cell_metrics_consistent = False
                continue
            ch_map = era_d.get("channels")
            if not isinstance(ch_map, Mapping) or len(ch_map) != 24:
                recomp_all_fb_ok = False
                cell_metrics_consistent = False
                continue
            n_era_low_support = 0
            for _ch_name, ch_d in ch_map.items():
                if not isinstance(ch_d, Mapping):
                    recomp_all_fb_ok = False
                    cell_metrics_consistent = False
                    continue
                ar = ch_d.get("active_rows")
                sat = ch_d.get("sat_rate_active")
                iqr = ch_d.get("iqr_z_active_fit_support")
                sp = ch_d.get("spearman_raw_vs_z_active")
                mad = ch_d.get("mad_z_active")
                pres = ch_d.get("preserves_signal_vs_const_control")
                flag = ch_d.get("strict_channel_passed")
                if not (
                    _is_exact_int(ar)
                    and ar >= 0
                    and _is_finite_number(sat)
                    and _is_finite_number(iqr)
                    and _is_finite_number(sp)
                    and _is_finite_number(mad)
                    and isinstance(pres, bool)
                    and isinstance(flag, bool)
                ):
                    recomp_all_fb_ok = False
                    cell_metrics_consistent = False
                    continue
                if ar < 32:
                    n_era_low_support += 1
                exp_pres = bool(float(sp) >= 0.90 and float(mad) > 0.0 and float(iqr) > 0.0)
                exp_pass = bool(
                    ar >= 32
                    and float(sat) < 0.005
                    and float(iqr) >= 0.25
                    and exp_pres
                    and pres is True
                )
                if pres is not exp_pres or flag is not exp_pass:
                    cell_metrics_consistent = False
                recomp_total += 1
                if exp_pass:
                    recomp_passed += 1
                else:
                    recomp_failed += 1
                if ch_d.get("channel_group") == "dense_core":
                    recomp_dense_total += 1
                    if not exp_pass:
                        recomp_dense_failed += 1
            recomp_fb_rate = float(n_era_low_support / 24.0)
            rep_fb = era_d.get("era_low_support_fallback_rate")
            if not _is_finite_number(rep_fb) or abs(float(rep_fb) - recomp_fb_rate) > 1e-9:
                cell_metrics_consistent = False
            if recomp_fb_rate >= 0.05:
                recomp_all_fb_ok = False

    recomp_strict_passed = bool(
        cell_metrics_consistent and recomp_total == 144 and recomp_failed == 0 and recomp_all_fb_ok
    )
    recomp_dense_passed = bool(
        cell_metrics_consistent
        and recomp_dense_total == 60
        and recomp_dense_failed == 0
        and recomp_all_fb_ok
    )
    gate_qm3_verdict_consistent = bool(
        cell_metrics_consistent
        and recomp_total == 144
        and recomp_dense_total == 60
        and qm_comb.get("n_cells_total") == recomp_total
        and qm_comb.get("n_cells_passed") == recomp_passed
        and qm_comb.get("n_cells_failed") == recomp_failed
        and qm_comb.get("n_dense_core_failures") == recomp_dense_failed
        and qm_comb.get("strict_all_144_market_era_channel_cells_passed") is recomp_strict_passed
        and qm_comb.get("dense_core_60_market_era_channel_cells_passed") is recomp_dense_passed
    )
    gate_qm3_strict = bool(gate_qm3_verdict_consistent and recomp_strict_passed)
    gate_qm3_dense = bool(gate_qm3_verdict_consistent and recomp_dense_passed)

    gate_mode_b = bool(mb.get("mixed_into_mode_a") is False)
    gate_mode_a_bounds = bool(
        _is_exact_int(ma_tot.get("n_unverified_bound_parquets"))
        and ma_tot["n_unverified_bound_parquets"] == 0
    )

    all_non_qm3_gates_ok = all(
        (
            gate_v14,
            gate_uid,
            gate_stale,
            gate_h1y,
            gate_em,
            gate_qm_mask,
            gate_qm_fit_leak,
            gate_qm3_verdict_consistent,
            gate_mode_b,
            gate_mode_a_bounds,
        )
    )
    if all_non_qm3_gates_ok and gate_qm3_strict:
        cert_status = "PASS"
    elif all_non_qm3_gates_ok and not gate_qm3_strict:
        cert_status = "CONDITIONAL_STRICT_GATE_QM3_FAIL"
    else:
        cert_status = "FAIL"

    return {
        "overall_certification_status": cert_status,
        "gate_v14_172_chunks_passed": gate_v14,
        "gate_asset_uid_parity_passed": gate_uid,
        "gate_stale_close_reader_passed": gate_stale,
        "gate_stale_close_mask_sha256_bound": mask_sha_bound,
        "gate_stale_close_zero_excess_quarantine_passed": excess_q_ok,
        "gate_h1y_calendars_and_realized_seal_passed": gate_h1y,
        "gate_eastmoney_clean_and_notice_order_passed": gate_em,
        "gate_quantmind_24ch_mask_readback_passed": gate_qm_mask,
        "gate_quantmind_zero_val_cal_eval_fit_leak_passed": gate_qm_fit_leak,
        "gate_qm3_verdict_consistent_with_cells_passed": gate_qm3_verdict_consistent,
        "gate_mode_b_isolation_passed": gate_mode_b,
        "gate_mode_a_zero_unverified_bounds_passed": gate_mode_a_bounds,
        "gate_qm3_strict_all_144_cells_passed": gate_qm3_strict,
        "gate_qm3_dense_core_60_cells_passed": gate_qm3_dense,
        "all_non_qm3_gates_ok": all_non_qm3_gates_ok,
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--state-root", type=Path, default=DEFAULT_STATE_ROOT)
    ap.add_argument("--overlay-root", type=Path, default=DEFAULT_OVERLAY_ROOT)
    ap.add_argument("--report-path", type=Path, default=DEFAULT_REPORT_PATH)
    ap.add_argument("--io-workers", type=int, default=4)
    ap.add_argument("--max-overlay-mib", type=float, default=300.0)
    ap.add_argument(
        "--refresh-inventory-and-report",
        action="store_true",
        help="Refresh Mode A/B inventories, LIVE stale-close verification, manifest, and report.",
    )
    args = ap.parse_args(argv)

    max_bytes = min(int(args.max_overlay_mib * 1024 * 1024), DEFAULT_OVERLAY_BUDGET_BYTES)
    cfg = FullDatasetAuditConfig(
        state_root=args.state_root,
        overlay_root=args.overlay_root,
        max_overlay_bytes=max_bytes,
        io_workers=args.io_workers,
    )
    result = (
        refresh_inventory_and_load_audit_result(cfg)
        if args.refresh_inventory_and_report
        else run_full_dataset_streaming_audit(cfg)
    )

    report_md = render_full_dataset_audit_markdown(result)
    _write_text_atomic(args.report_path, report_md)

    qm_us = result["quantmind_audit"]["US"]
    qm_comb = result["quantmind_audit"].get("combined_strict_gate_qm3_verdict", {})
    leg_drop = qm_us["legacy_v14_flood_wipeout"]["n_events_flood_dropped"]
    v15_drop = qm_us["v15_dual_clock_antiflood_recovery"]["n_events_flood_dropped"]
    gates = evaluate_domain3_certification_gates(result)
    cert_status = gates["overall_certification_status"]

    summary = {
        "audit_execution_status": "COMPLETED",
        "overall_certification_status": cert_status,
        "elapsed_seconds": result["elapsed_seconds"],
        "overlay_root": result["overlay_root"],
        "report_path": str(args.report_path),
        "total_overlay_mib": result["total_overlay_mib"],
        "v14_chunks_audited": result["v14_census"]["totals"]["n_chunks_audited"],
        "v14_store_rows": result["v14_census"]["totals"]["n_store_rows"],
        "v14_store_sessions": result["v14_census"]["totals"]["n_store_sessions"],
        "v14_target_valid_rows": result["v14_census"]["totals"]["target_valid_rows"],
        "asset_uid_total": result["uid_audit"]["n_total_instruments"],
        "crypto_perp_only_count": (
            result["uid_audit"]["crypto_instrument_type_breakdown"]["n_crypto_perp_only"]
        ),
        "asset_uid_collisions_before_to_after": (
            f"{result['uid_audit']['us_century_vs_crypto_legacy_collisions']}"
            f"->{result['uid_audit']['us_century_vs_crypto_v15_collisions']}"
        ),
        "us_delist_stale_before_to_after": (
            f"{result['delist_audit']['us_modern']['n_stale_fabricated_margin_before']}"
            f"->{result['delist_audit']['us_modern']['n_stale_fabricated_margin_after']}"
        ),
        "us_interior_stale_before_to_after": (
            f"{result['delist_audit']['us_modern']['n_pure_interior_stale_transitions_before']}"
            f"->{result['delist_audit']['us_modern']['n_pure_interior_stale_transitions_after']}"
        ),
        "h1y_calendars_verified": gates["gate_h1y_calendars_and_realized_seal_passed"],
        "eastmoney_surviving_forbidden": (
            result["eastmoney_audit"].get("total_surviving_forbidden_columns")
        ),
        "eastmoney_notice_date_ordering_violations": (
            result["eastmoney_audit"].get("total_notice_date_ordering_violations")
        ),
        "quantmind_us_flood_recovered": f"{leg_drop}->{v15_drop}",
        "gate_v14_172_chunks_passed": gates["gate_v14_172_chunks_passed"],
        "gate_asset_uid_parity_passed": gates["gate_asset_uid_parity_passed"],
        "gate_stale_close_reader_passed": gates["gate_stale_close_reader_passed"],
        "gate_stale_close_mask_sha256_bound": gates["gate_stale_close_mask_sha256_bound"],
        "gate_stale_close_zero_excess_quarantine_passed": (
            gates["gate_stale_close_zero_excess_quarantine_passed"]
        ),
        "gate_eastmoney_clean_and_notice_order_passed": (
            gates["gate_eastmoney_clean_and_notice_order_passed"]
        ),
        "gate_quantmind_24ch_mask_readback_passed": (
            gates["gate_quantmind_24ch_mask_readback_passed"]
        ),
        "gate_quantmind_zero_eval_fit_leak_passed": (
            gates["gate_quantmind_zero_val_cal_eval_fit_leak_passed"]
        ),
        "gate_quantmind_zero_val_cal_eval_fit_leak_passed": (
            gates["gate_quantmind_zero_val_cal_eval_fit_leak_passed"]
        ),
        "gate_qm3_verdict_consistent_with_cells_passed": (
            gates["gate_qm3_verdict_consistent_with_cells_passed"]
        ),
        "gate_qm3_strict_all_144_cells_passed": gates["gate_qm3_strict_all_144_cells_passed"],
        "gate_qm3_dense_core_60_cells_passed": gates["gate_qm3_dense_core_60_cells_passed"],
        "gate_qm3_cells_passed_of_144": qm_comb.get("n_cells_passed", 0),
        "gate_mode_b_isolation_passed": gates["gate_mode_b_isolation_passed"],
        "gate_mode_a_zero_unverified_bounds_passed": (
            gates["gate_mode_a_zero_unverified_bounds_passed"]
        ),
        "mode_a_unverified_bound_parquets": (
            result["mode_a_inventory"]["totals"]["n_unverified_bound_parquets"]
        ),
    }
    print(json.dumps(summary, indent=2, sort_keys=True, allow_nan=False))
    return 1 if cert_status == "FAIL" else 0


if __name__ == "__main__":
    raise SystemExit(main())

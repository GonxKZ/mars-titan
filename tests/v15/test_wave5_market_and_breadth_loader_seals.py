"""Wave 5 permanent regression seals for multi-market (US/CN/CRYPTO), extended breadth, & .v15b.

Covers the 8 mandatory invariants specified in `#1672` / `#1768`:
1. Real Mode-A `US`, `CN`, `CRYPTO` slices yield pairwise distinct `eval_panel_sha256`, exact
   market provenance, exact FM-8 partition sets (`[17]`, `[35]`, `[52]`), CN-only calendar days,
   and CRYPTO `TRAIN <= 17149` / `DEV` `15..184` + `DS1_PRE2000_UNAVAILABLE_FOR_CRYPTO`.
2. Real `panels/CN` passes microstructure-exact `INV-85-R2` (`passed=True`, `>= 400` matched
   pairs, raw OHLCV+DV finiteness parity), while a poisoned CN panel & poisoned CRYPTO block
   both fail closed.
3. Real `disk_panel` `breadth=1024` (`g4_pro6000_96g`) loads true `1024` assets on BOTH `US` and
   `CN` (`actual_dev_max_assets == 1024`, never silently capped to `256`), with distinct
   `eval_panel_sha256(US, 1024) != eval_panel_sha256(US, 256)`.
4. `Layer0SharedSwitches` keeps `allow_extended_breadth=False` backward-compatible while
   unlocking `4..15300` when `allow_extended_breadth=True`, and the physical slice guard
   forwards `target_breadth` to BOTH `_load_flat_panel_market` and `_load_session_store`.
5. Hostile fail-closed kills for `MARKET_PROVENANCE_MISMATCH`, `LOADER_MARKET_MISMATCH`,
   `MARKET_FM8_MISMATCH`, `REQUESTED_BREADTH_EXCEEDS_MARKET_UNIVERSE`,
   `DISK_PANEL_SILENT_256_CAP_DETECTED`, `LOADER_SILENT_BREADTH_TRUNCATION`,
   `PANEL_CALENDAR_MISMATCH`, and Wave 3F campaign provenance integrity breaches.
6. Dense & `active_csr` `.v15b` slabs for `CN` & `CRYPTO` stamp `sess["market"]`, use canonical
   market default FM-8 (`35`/`52`, never `17`), clamp `titans_table_cap <= MARKET_UNIVERSE_CAP`,
   and fail closed on cross-market FM-8 contamination (`V15B_MARKET_FM8_MISMATCH`).
7. `0-ULP` backward compatibility: Wave 3C default Discovery seal STILL rejects `--market CN`
   (`DISCOVERY_MARKET_SEAL_BREACH`), unlocks with `--allow-confirmation-reserve`, and real
   `US Top-256` DEV preserves the exact certified `eval_panel_sha256`.
8. Wave 3F `9/9` upstream cryptographic SHA-256 pins (including updated `run_wave3d`) verify
   bit-exact, and pure-stdlib multi-market `US`/`CN`/`CRYPTO` CLI parsing runs with `0`
   `torch`/`numpy` imports and `<= 45 MiB` RSS.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from mars_titan.ops import wave3c_baremetal_turbo_v15b_and_profiler as v15b
from mars_titan.v15.campaigns import mode_a_campaign_runtime as w3
from mars_titan.v15.campaigns.registry import load_v15_module

REPO_ROOT = Path(__file__).resolve().parents[2]
W3F_RUNNER_PATH = REPO_ROOT / "scripts" / "run_wave3f_5family_predictive_breakthrough_campaign.py"
DEFAULT_SEALED_ROOT = Path("/home/gonzalo/.local/state/mars-titan/dataset_v15_purified_sealed")
# Exact US Top-256 DEV eval_panel_sha256 under HEAD physical Mode-A slice guard (`T6C-M-P0-04`:
# `ep <= 18627` -> `n_dev_raw=755`, `n_dev_sessions=753`, `n_dev_obs=191,954`, `d_end=18626`).
US_TOP256_CERTIFIED_DEV_SHA256 = "bf13286197c847272a86f099221d59c77193fbe47bbce27abec32370ab88244a"


def _load_runners() -> tuple[Any, Any, Any]:
    w3c = load_v15_module("run_wave3c_5family_mastery_campaign")
    w3d = load_v15_module("run_wave3d_5family_mastery_campaign")
    w3f = load_v15_module("run_wave3f_5family_predictive_breakthrough_campaign")
    return w3c, w3d, w3f


def _has_real_sealed_corpus() -> bool:
    return (
        (
            DEFAULT_SEALED_ROOT / "dataset_v14_complete" / "panels" / "US" / "session_epochs.npy"
        ).is_file()
        and (
            DEFAULT_SEALED_ROOT / "dataset_v14_complete" / "panels" / "CN" / "session_epochs.npy"
        ).is_file()
        and (
            DEFAULT_SEALED_ROOT
            / "dataset_v14_complete"
            / "store"
            / "CRYPTO"
            / "modern"
            / "manifest.json"
        ).is_file()
    )


def _zero_pred_eval_sha(w3d: Any, dev_sessions: list[dict[str, Any]]) -> str:
    zero_preds = [np.zeros((int(s["prices"].shape[0]),), dtype=np.float64) for s in dev_sessions]
    zero_q9 = [np.zeros((int(s["prices"].shape[0]), 9), dtype=np.float64) for s in dev_sessions]
    has_fp = bool(dev_sessions) and all(
        ("fp_outcome" in s and "fp_hit_step" in s and "fp_valid" in s) for s in dev_sessions
    )
    if has_fp:
        k_steps = 20
        for s in dev_sessions:
            hs = s["fp_hit_step"]
            hs_np = hs.detach().cpu().numpy() if hasattr(hs, "detach") else np.asarray(hs)
            if hs_np.size > 0:
                k_steps = max(k_steps, int(np.max(hs_np)) + 1)
        p_u = 1.0 / float(2 * k_steps + 1)
        fp_up = [
            np.full((int(s["prices"].shape[0]), k_steps), p_u, dtype=np.float64)
            for s in dev_sessions
        ]
        fp_dn = [
            np.full((int(s["prices"].shape[0]), k_steps), p_u, dtype=np.float64)
            for s in dev_sessions
        ]
        fp_sv = [np.full((int(s["prices"].shape[0]),), p_u, dtype=np.float64) for s in dev_sessions]
    else:
        fp_up = fp_dn = fp_sv = None
    res = w3d.evaluate_oos_validation_metrics_fp64(
        dev_sessions,
        zero_preds,
        zero_q9,
        fp_p_up_steps=fp_up,
        fp_p_down_steps=fp_dn,
        fp_p_surv=fp_sv,
    )
    sha = str(res["eval_panel_sha256"])
    assert len(sha) == 64
    int(sha, 16)
    return sha


def _make_minimal_session(
    day_int: int,
    n_assets: int,
    *,
    market: str = "US",
    fm8: int = 17,
) -> dict[str, Any]:
    return {
        "day_int": int(day_int),
        "market": str(market),
        "asset_ids": torch.arange(1, n_assets + 1, dtype=torch.int64),
        "prices": torch.zeros((n_assets, 16), dtype=torch.float32),
        "active_mask": torch.ones((n_assets,), dtype=torch.bool),
        "valid_mask": torch.ones((n_assets,), dtype=torch.bool),
        "is_core_mask": torch.ones((n_assets,), dtype=torch.bool),
        "fm8_partition_ids": torch.full((n_assets,), int(fm8), dtype=torch.int64),
        "target_returns": torch.zeros((n_assets, 4), dtype=torch.float32),
        "target_valid_mask": torch.ones((n_assets,), dtype=torch.bool),
        "y_h4": torch.zeros((n_assets, 4), dtype=torch.float32),
        "valid_h4": torch.ones((n_assets, 4), dtype=torch.bool),
        "mat_days_h4": torch.tensor(
            [day_int + 2, day_int + 6, day_int + 11, day_int + 22], dtype=torch.int64
        ),
        "dds_sigma": torch.full((n_assets,), 0.02, dtype=torch.float32),
        "realized_vol": torch.full((n_assets,), 0.02, dtype=torch.float32),
        "adv_usd": torch.full((n_assets,), 1.0e7, dtype=torch.float32),
        "adv_usd_t": torch.full((n_assets,), 1.0e7, dtype=torch.float32),
    }


def test_01_distinct_eval_panel_sha256_and_fm8_across_us_cn_crypto(tmp_path: Path) -> None:
    """Real Mode-A US/CN/CRYPTO load distinct markets, calendars, FM-8 codes, and eval SHAs."""
    if not _has_real_sealed_corpus():
        pytest.skip(f"Sealed Mode-A corpus unavailable at {DEFAULT_SEALED_ROOT}")

    _, w3d, _ = _load_runners()
    eval_shas: dict[str, str] = {}
    dev_days_by_mkt: dict[str, set[int]] = {}
    expected_fm8 = {"US": [17], "CN": [35], "CRYPTO": [52]}

    for mkt in ("US", "CN", "CRYPTO"):
        cfg = w3d.Wave3DCampaignConfig(
            hardware_profile="rtx5050_8g",
            market=mkt,
            breadth=64,
            data_source="disk_panel",
            sealed_root=DEFAULT_SEALED_ROOT,
            max_train_sessions=60,
            max_dev_sessions=30,
            out_dir=tmp_path / f"t01_{mkt.lower()}",
        )
        assert cfg.source_names == w3d.MARKET_DEFAULT_SOURCE_NAMES[mkt]
        splits, meta = w3d.load_mode_a_splits_for_wave3d(cfg)

        prov = meta["load_meta"]["provenance_receipt"]
        assert prov["loaded_market"] == mkt
        assert prov["active_fm8_codes"] == expected_fm8[mkt]
        assert len(splits["train"]) > 0
        assert len(splits["dev"]) > 0

        tr_days = [int(s["day_int"]) for s in splits["train"]]
        dv_days = [int(s["day_int"]) for s in splits["dev"]]
        assert max(tr_days) <= w3d.MODE_A_TRAIN_MAX_DAY
        assert min(dv_days) >= w3d.MODE_A_TRAIN_MAX_DAY + 1
        assert max(dv_days) <= w3.DEV_END_DAY
        for d in tr_days + dv_days:
            assert not (w3.RESERVE_2006_START_DAY <= d <= w3.RESERVE_2009_END_DAY)

        dev_days_by_mkt[mkt] = set(dv_days)
        eval_shas[mkt] = _zero_pred_eval_sha(w3d, list(splits["dev"]))

        if mkt == "CRYPTO":
            assert prov["loaded_source_relpath"] == "dataset_v14_complete/store/CRYPTO/modern"
            dev_widths = [int(s["prices"].shape[0]) for s in splits["dev"]]
            assert min(dev_widths) >= 15
            assert max(dev_widths) <= 64

    assert len(set(eval_shas.values())) == 3, (
        f"Markets collapsed to identical eval SHA: {eval_shas}"
    )
    assert dev_days_by_mkt["CN"] != dev_days_by_mkt["US"], "CN DEV calendar must differ from US"

    # Fail-closed DS1 pre-2000 rejection on CRYPTO
    with pytest.raises(RuntimeError, match="DS1_PRE2000_UNAVAILABLE_FOR_CRYPTO"):
        w3._load_mode_a_discovery_splits(
            w3.Wave3CampaignConfig(
                sealed_root=DEFAULT_SEALED_ROOT,
                market="CRYPTO",
                allow_confirmation_reserve=True,
                layer0=w3.Layer0SharedSwitches(
                    breadth=64,
                    ssl_epochs=1,
                    w_pre2000=0.03,
                ),
            )
        )


def test_02_cn_inv85_r2_passes_real_panel_and_catches_poison(tmp_path: Path) -> None:
    """Real panels/CN passes INV-85-R2 without relaxed gates; poisoned CN & CRYPTO fail closed."""
    if not _has_real_sealed_corpus():
        pytest.skip(f"Sealed Mode-A corpus unavailable at {DEFAULT_SEALED_ROOT}")

    sym_mod = load_v15_module("symmetric_ohlcv_3channel_and_inv85")
    _, w3d, _ = _load_runners()
    cn_cfg = w3.Wave3CampaignConfig(
        sealed_root=DEFAULT_SEALED_ROOT,
        market="CN",
        allow_confirmation_reserve=True,
        layer0=w3.Layer0SharedSwitches(breadth=64),
    )
    cn_rec = w3._run_startup_inv85_panel_certification(
        cn_cfg,
        actual_train_end_day=w3d.MODE_A_TRAIN_MAX_DAY,
        include_symmetric_3channel=True,
        sym_mod=sym_mod,
        vol_mod=None,
        np_mod=np,
    )
    assert cn_rec["passed"] is True
    assert cn_rec["certification_scope"] == "cn_adv_rv_matched_limit_lock_exact"
    assert len(cn_rec.get("violations", ())) == 0
    assert int(cn_rec["cn_matched_pairs"]) >= 400
    assert float(cn_rec["cn_raw_finite_rate_cont"]) >= 0.999
    assert float(cn_rec["cn_raw_finite_rate_exit"]) >= 0.999
    assert (
        abs(float(cn_rec["cn_raw_finite_rate_cont"]) - float(cn_rec["cn_raw_finite_rate_exit"]))
        <= 0.01
    )

    # Poisoned synthetic CN panel: exiting stocks have NaNs in close_adj -> must fail closed!
    p_root = tmp_path / "poison_cn_root"
    p_cn = p_root / "dataset_v14_complete" / "panels" / "CN"
    p_cn.mkdir(parents=True)
    n_days, n_cols = 540, 520
    epochs = np.arange(17400, 17400 + n_days, dtype=np.int64)
    rng = np.random.default_rng(1234)
    base_px = np.exp(np.cumsum(rng.normal(0.0, 0.012, size=(n_days, n_cols)), axis=0)) * 20.0
    op = (base_px * (1.0 + rng.normal(0.0, 0.002, size=(n_days, n_cols)))).astype(np.float32)
    cl = base_px.astype(np.float32)
    hi = (np.maximum(op, cl) * 1.008).astype(np.float32)
    lo = (np.minimum(op, cl) * 0.992).astype(np.float32)
    dv = np.full((n_days, n_cols), 2.5e6, dtype=np.float32)
    act = np.ones((n_days, n_cols), dtype=bool)
    # 70 exiting added stocks exit at day 380 (>=300 active, <=480 last_bar) & carry NaN close_adj
    act[381:, 450:] = False
    cl[280:381, 450:] = np.nan

    np.save(p_cn / "session_epochs.npy", epochs)
    np.save(p_cn / "active_mask.npy", act)
    np.save(p_cn / "open_adj.npy", op)
    np.save(p_cn / "high_adj.npy", hi)
    np.save(p_cn / "low_adj.npy", lo)
    np.save(p_cn / "close_adj.npy", cl)
    np.save(p_cn / "dollar_vol_raw.npy", dv)
    (p_cn / "meta.json").write_text(json.dumps({"base_tickers": 250}), encoding="utf-8")

    poison_cfg = w3.Wave3CampaignConfig(
        sealed_root=p_root,
        market="CN",
        allow_confirmation_reserve=True,
        layer0=w3.Layer0SharedSwitches(breadth=64),
    )
    with pytest.raises(RuntimeError, match="CN_RAW_OHLCV_FINITE_PARITY_BREACH"):
        w3._run_startup_inv85_panel_certification(
            poison_cfg,
            actual_train_end_day=w3d.MODE_A_TRAIN_MAX_DAY,
            include_symmetric_3channel=True,
            sym_mod=sym_mod,
            vol_mod=None,
            np_mod=np,
        )

    # CRYPTO fallback path catches temporal breach and non-finite active block
    cr_cfg = w3.Wave3CampaignConfig(
        sealed_root=tmp_path / "missing_panel_root",
        market="CRYPTO",
        allow_confirmation_reserve=True,
        layer0=w3.Layer0SharedSwitches(breadth=64),
    )
    with pytest.raises(RuntimeError, match="CRYPTO_INV85_TEMPORAL_SEAL_BREACH"):
        w3._run_startup_inv85_panel_certification(
            cr_cfg,
            actual_train_end_day=w3d.MODE_A_TRAIN_MAX_DAY,
            include_symmetric_3channel=True,
            sym_mod=sym_mod,
            vol_mod=None,
            np_mod=np,
            fallback_blocks={"prices": np.zeros((2, 4, 16), dtype=np.float32)},
            fallback_active_mask=np.ones((2, 4), dtype=bool),
            fallback_days=np.array([18627, 18628], dtype=np.int64),
        )
    bad_blk = np.zeros((2, 4, 16), dtype=np.float32)
    bad_blk[0, 1, 3] = np.nan
    with pytest.raises(RuntimeError, match="CRYPTO_INV85_NON_FINITE_ACTIVE_BLOCK"):
        w3._run_startup_inv85_panel_certification(
            cr_cfg,
            actual_train_end_day=w3d.MODE_A_TRAIN_MAX_DAY,
            include_symmetric_3channel=True,
            sym_mod=sym_mod,
            vol_mod=None,
            np_mod=np,
            fallback_blocks={"prices": bad_blk},
            fallback_active_mask=np.ones((2, 4), dtype=bool),
            fallback_days=np.array([17540, 17541], dtype=np.int64),
        )


def test_03_disk_panel_breadth_1024_never_silently_caps_to_256(tmp_path: Path) -> None:
    """Real US & CN disk_panel at breadth=1024 load true 1024 assets (zero silent 256 cap)."""
    if not _has_real_sealed_corpus():
        pytest.skip(f"Sealed Mode-A corpus unavailable at {DEFAULT_SEALED_ROOT}")

    _, w3d, _ = _load_runners()
    us_1024_sha = ""
    for mkt in ("US", "CN"):
        cfg_1024 = w3d.Wave3DCampaignConfig(
            hardware_profile="g4_pro6000_96g",
            market=mkt,
            breadth=1024,
            data_source="disk_panel",
            sealed_root=DEFAULT_SEALED_ROOT,
            max_train_sessions=20,
            max_dev_sessions=10,
            out_dir=tmp_path / f"t03_{mkt.lower()}_1024",
        )
        splits_1024, meta_1024 = w3d.load_mode_a_splits_for_wave3d(cfg_1024)
        prov = meta_1024["load_meta"]["provenance_receipt"]
        assert prov["loaded_market"] == mkt
        assert int(prov["actual_dev_max_assets"]) == 1024
        assert int(prov["actual_dev_median_assets"]) == 1024
        assert int(prov["market_universe_cap"]) > 1024
        tcap_1024 = int(meta_1024["load_meta"]["titans_table_cap"])
        assert 4096 <= tcap_1024 <= w3d.MARKET_UNIVERSE_CAP[mkt]
        assert all(int(s["prices"].shape[0]) == 1024 for s in splits_1024["dev"])
        if mkt == "US":
            us_1024_sha = _zero_pred_eval_sha(w3d, list(splits_1024["dev"]))

    cfg_256 = w3d.Wave3DCampaignConfig(
        hardware_profile="g4_pro6000_96g",
        market="US",
        breadth=256,
        data_source="disk_panel",
        sealed_root=DEFAULT_SEALED_ROOT,
        max_train_sessions=20,
        max_dev_sessions=10,
        out_dir=tmp_path / "t03_us_256",
    )
    splits_256, _ = w3d.load_mode_a_splits_for_wave3d(cfg_256)
    us_256_sha = _zero_pred_eval_sha(w3d, list(splits_256["dev"]))
    assert us_1024_sha != us_256_sha, "US N=1024 eval panel must differ from N=256"


def test_04_ds1_ssl_and_session_store_honor_extended_breadth() -> None:
    """Layer0SharedSwitches and physical slice guard honor extended breadth on panel & store."""
    w3c, _, _ = _load_runners()

    # Default allow_extended_breadth=False preserves strict ALLOWED_BREADTHS=(64, 256) seal
    with pytest.raises(ValueError, match="Invalid breadth=1024"):
        w3.Layer0SharedSwitches(breadth=1024)

    sw_1024 = w3.Layer0SharedSwitches(breadth=1024, allow_extended_breadth=True)
    assert sw_1024.breadth == 1024
    sw_max = w3.Layer0SharedSwitches(breadth=15300, allow_extended_breadth=True)
    assert sw_max.breadth == 15300
    with pytest.raises(ValueError, match="Invalid extended breadth=15301"):
        w3.Layer0SharedSwitches(breadth=15301, allow_extended_breadth=True)

    # Verify slice guard wraps BOTH _load_flat_panel_market and _load_session_store
    calls: list[tuple[str, int, int]] = []
    ep_dummy = np.array([17100, 17540, 18627, 18628], dtype=np.int64)

    class _FakeLoader:
        def _load_npy(self, relpath: str, mmap_mode: str | None = None) -> Any:
            return ep_dummy

        def _load_flat_panel_market(
            self,
            market: str,
            *,
            max_assets: int,
            min_day: int | None,
            max_day: int,
            max_sessions: int,
            **kwargs: Any,
        ) -> list[dict[str, Any]]:
            calls.append(("panel", int(max_day), int(max_assets)))
            return []

        def _load_session_store(
            self,
            rel_dir: str,
            *,
            market: str,
            max_assets: int,
            min_day: int | None,
            max_day: int,
            max_sessions: int,
            **kwargs: Any,
        ) -> list[dict[str, Any]]:
            calls.append(("store", int(max_day), int(max_assets)))
            return []

    inst = _FakeLoader()
    w3c._install_physical_mode_a_slice_guard(
        inst,
        history_mode="recent_1008",
        np_mod=np,
        target_breadth=1024,
    )
    inst._load_flat_panel_market(
        "CN", max_assets=256, min_day=17000, max_day=25000, max_sessions=500
    )
    inst._load_session_store(
        "dataset_v14_complete/store/CRYPTO/modern",
        market="CRYPTO",
        max_assets=256,
        min_day=17000,
        max_day=25000,
        max_sessions=500,
    )

    assert calls == [
        ("panel", w3.DEV_END_DAY, 1024),
        ("store", w3.DEV_END_DAY, 1024),
    ]


def test_05_fail_closed_kills_for_silent_fallback_256_cap_and_calendar_mismatch(
    tmp_path: Path,
) -> None:
    """Hostile fail-closed checks reject every market/FM-8/breadth/calendar silent corruption."""
    w3c, w3d, w3f = _load_runners()

    # 1. Config-level universe cap rejection on Wave 3D and Wave 3F
    with pytest.raises(w3d.Wave3DSealError, match="REQUESTED_BREADTH_EXCEEDS_MARKET_UNIVERSE"):
        w3d.Wave3DCampaignConfig(
            hardware_profile="g4_pro6000_96g",
            market="CRYPTO",
            breadth=1024,
            data_source="disk_panel",
        )
    with pytest.raises(w3f.Wave3FSealError, match="REQUESTED_BREADTH_EXCEEDS_MARKET_UNIVERSE"):
        w3f.Wave3FCampaignConfig(
            hardware_profile="g4_pro6000_96g",
            market="CN",
            breadth=6000,
            data_source="disk_panel",
        )

    cfg_cn = w3d.Wave3DCampaignConfig(
        hardware_profile="g4_pro6000_96g",
        market="CN",
        breadth=64,
        data_source="disk_panel",
    )
    cn_ok = {
        "train": [_make_minimal_session(17140, 64, market="CN", fm8=35)],
        "dev": [_make_minimal_session(17540, 64, market="CN", fm8=35)],
    }

    # 2. MARKET_PROVENANCE_MISMATCH
    bad_sess_mkt = {
        "train": [_make_minimal_session(17140, 64, market="US", fm8=35)],
        "dev": [_make_minimal_session(17540, 64, market="US", fm8=35)],
    }
    with pytest.raises(w3d.Wave3DSealError, match="MARKET_PROVENANCE_MISMATCH"):
        w3d._verify_loaded_market_and_breadth_fail_closed(
            bad_sess_mkt, cfg=cfg_cn, loaded_meta={"loaded_market": "CN"}
        )

    # 3. LOADER_MARKET_MISMATCH
    with pytest.raises(w3d.Wave3DSealError, match="LOADER_MARKET_MISMATCH"):
        w3d._verify_loaded_market_and_breadth_fail_closed(
            cn_ok, cfg=cfg_cn, loaded_meta={"loaded_market": "US"}
        )

    # 4. MARKET_FM8_MISMATCH (CN session carrying US fm8=17)
    bad_fm8 = {
        "train": [_make_minimal_session(17140, 64, market="CN", fm8=17)],
        "dev": [_make_minimal_session(17540, 64, market="CN", fm8=17)],
    }
    with pytest.raises(w3d.Wave3DSealError, match="MARKET_FM8_MISMATCH"):
        w3d._verify_loaded_market_and_breadth_fail_closed(
            bad_fm8, cfg=cfg_cn, loaded_meta={"loaded_market": "CN"}
        )

    # 5. DISK_PANEL_SILENT_256_CAP_DETECTED
    cfg_us_1024 = w3d.Wave3DCampaignConfig(
        hardware_profile="g4_pro6000_96g",
        market="US",
        breadth=1024,
        data_source="disk_panel",
    )
    us_capped_256 = {
        "train": [_make_minimal_session(17140, 256, market="US", fm8=17)],
        "dev": [_make_minimal_session(17540, 256, market="US", fm8=17)],
    }
    with pytest.raises(w3d.Wave3DSealError, match="DISK_PANEL_SILENT_256_CAP_DETECTED"):
        w3d._verify_loaded_market_and_breadth_fail_closed(
            us_capped_256,
            cfg=cfg_us_1024,
            loaded_meta={"loaded_market": "US", "panel_min_active_dev": 4058},
        )

    # 6. LOADER_SILENT_BREADTH_TRUNCATION
    us_trunc_512 = {
        "train": [_make_minimal_session(17140, 512, market="US", fm8=17)],
        "dev": [_make_minimal_session(17540, 512, market="US", fm8=17)],
    }
    with pytest.raises(w3d.Wave3DSealError, match="LOADER_SILENT_BREADTH_TRUNCATION"):
        w3d._verify_loaded_market_and_breadth_fail_closed(
            us_trunc_512,
            cfg=cfg_us_1024,
            loaded_meta={"loaded_market": "US", "panel_min_active_dev": 4058},
        )

    # 7. PANEL_CALENDAR_MISMATCH in _build_panel_arrays_for_sessions
    fake_root = tmp_path / "cal_mismatch_root"
    p_cn = fake_root / "dataset_v14_complete" / "panels" / "CN"
    p_cn.mkdir(parents=True)
    np.save(p_cn / "session_epochs.npy", np.array([17540, 17541], dtype=np.int64))
    for fn in (
        "open_adj.npy",
        "high_adj.npy",
        "low_adj.npy",
        "close_adj.npy",
        "dollar_vol_raw.npy",
    ):
        np.save(p_cn / fn, np.ones((2, 8), dtype=np.float32))
    np.save(p_cn / "active_mask.npy", np.ones((2, 8), dtype=bool))
    with pytest.raises(RuntimeError, match="PANEL_CALENDAR_MISMATCH"):
        w3c._build_panel_arrays_for_sessions(
            [_make_minimal_session(17542, 8, market="CN", fm8=35)],
            sealed_root=fake_root,
            market="CN",
            breadth=8,
            np_mod=np,
            fail_closed_on_missing_disk_days=True,
        )

    # 8. Wave 3F campaign integrity provenance gate catches market/FM-8/256-cap tampering
    cfg_3f = w3f.Wave3FCampaignConfig(
        hardware_profile="g4_pro6000_96g",
        market="CN",
        families=("F1",),
        seeds=(42,),
        breadth=1024,
        data_source="disk_panel",
    )
    fails = w3f.evaluate_wave3f_campaign_integrity_failures(
        cfg_3f,
        [{"family": "F1", "seed": 42}],
        data_meta={
            "data_source": "disk_panel",
            "load_provenance": {
                "loaded_market": "US",
                "active_fm8_codes": [17],
                "actual_dev_max_assets": 256,
            },
        },
    )
    assert any("CAMPAIGN_LOADED_MARKET_MISMATCH" in f for f in fails)
    assert any("CAMPAIGN_MARKET_FM8_MISMATCH" in f for f in fails)
    assert any("CAMPAIGN_DISK_PANEL_SILENT_256_CAP_DETECTED" in f for f in fails)


def test_06_v15b_slab_market_fm8_and_clamped_titans_cap(tmp_path: Path) -> None:
    """Dense & active_csr .v15b slabs preserve CN/CRYPTO market/FM-8 and clamp titans_table_cap."""
    _, w3d, _ = _load_runners()
    days = np.array([17120, 17121, 17122, 17123, 17540, 17541, 17542, 17543], dtype=np.int64)
    n_t = int(days.size)
    mat_arr = np.stack([days + 2, days + 6, days + 11, days + 22], axis=-1).astype(np.int64)
    rng = np.random.default_rng(5050)

    # A. Dense CN slab WITHOUT explicit fm8_partition_ids -> canonical default FM-8=35 (never 17!)
    cn_dense = tmp_path / "cn_dense_default_fm8.v15b"
    n_cn = 64
    v15b.write_v15b_slab(
        cn_dense,
        provenance=v15b.V15BProvenance(
            dataset_sha256="1" * 64,
            sanitizer_version="v15.2",
            market="CN",
            era="modern_recent",
            max_epoch_day=int(days.max()),
            breadth=n_cn,
            actual_train_end_day=17123,
            storage_layout="dense",
            code_sha256="2" * 64,
            config_sha256="3" * 64,
            source_names=("sealed_v15_mode_a_cn",),
        ),
        epoch_days=days,
        gpu_neural={
            "prices": rng.normal(0.0, 1.0, size=(n_t, n_cn, 16)).astype(np.float32),
            "y_h4": rng.normal(0.0, 0.02, size=(n_t, n_cn, 4)).astype(np.float32),
            "valid_h4": np.ones((n_t, n_cn, 4), dtype=bool),
        },
        cpu_eval_tape={"mat_days_h4": mat_arr},
    )
    sp_cn, meta_cn = w3d.load_mode_a_splits_for_wave3d(
        w3d.Wave3DCampaignConfig(
            hardware_profile="rtx5050_8g",
            market="CN",
            data_source="v15b_slab",
            breadth=n_cn,
            v15b_path=cn_dense,
            sealed_root=tmp_path / "no_disk_fallback",
            out_dir=tmp_path / "cn_dense_out",
        )
    )
    assert all(s["market"] == "CN" for s in sp_cn["train"] + sp_cn["dev"])
    assert meta_cn["load_meta"]["provenance_receipt"]["loaded_market"] == "CN"
    assert meta_cn["load_meta"]["provenance_receipt"]["active_fm8_codes"] == [35]
    assert int(meta_cn["enrichment_meta"]["titans_table_cap"]) <= w3d.MARKET_UNIVERSE_CAP["CN"]

    # B. Active-CSR CRYPTO slab at breadth=256 -> titans_table_cap clamped <= 431 (not 4*256=1024!)
    cr_csr = tmp_path / "crypto_csr_256.v15b"
    n_cr = 256
    row_ptr = np.arange(0, (n_t + 1) * n_cr, n_cr, dtype=np.int64)
    v15b.write_v15b_slab(
        cr_csr,
        provenance=v15b.V15BProvenance(
            dataset_sha256="4" * 64,
            sanitizer_version="v15.2",
            market="CRYPTO",
            era="modern_recent",
            max_epoch_day=int(days.max()),
            breadth=n_cr,
            actual_train_end_day=17123,
            storage_layout="active_csr",
            code_sha256="5" * 64,
            config_sha256="6" * 64,
            source_names=("sealed_v15_mode_a_crypto",),
        ),
        epoch_days=days,
        meta_arrays={"row_ptr": row_ptr},
        gpu_neural={
            "prices": rng.normal(0.0, 1.0, size=(n_t * n_cr, 16)).astype(np.float32),
            "y_h4": rng.normal(0.0, 0.02, size=(n_t * n_cr, 4)).astype(np.float32),
            "valid_h4": np.ones((n_t * n_cr, 4), dtype=bool),
            "asset_ids": np.tile(np.arange(1, n_cr + 1, dtype=np.int64), n_t),
            "fm8_partition_ids": np.full((n_t * n_cr,), 52, dtype=np.int64),
        },
        cpu_eval_tape={"mat_days_h4": mat_arr},
    )
    sp_cr, meta_cr = w3d.load_mode_a_splits_for_wave3d(
        w3d.Wave3DCampaignConfig(
            hardware_profile="rtx5050_8g",
            market="CRYPTO",
            data_source="v15b_slab",
            breadth=n_cr,
            v15b_path=cr_csr,
            sealed_root=tmp_path / "no_disk_fallback",
            out_dir=tmp_path / "cr_csr_out",
        )
    )
    assert all(s["market"] == "CRYPTO" for s in sp_cr["train"] + sp_cr["dev"])
    assert meta_cr["load_meta"]["provenance_receipt"]["active_fm8_codes"] == [52]
    assert int(meta_cr["enrichment_meta"]["titans_table_cap"]) == w3d.MARKET_UNIVERSE_CAP["CRYPTO"]

    # C. Hostile CN slab carrying US FM-8=17 must fail closed with V15B_MARKET_FM8_MISMATCH
    cn_bad_fm8 = tmp_path / "cn_poison_fm8_17.v15b"
    v15b.write_v15b_slab(
        cn_bad_fm8,
        provenance=v15b.V15BProvenance(
            dataset_sha256="7" * 64,
            sanitizer_version="v15.2",
            market="CN",
            era="modern_recent",
            max_epoch_day=int(days.max()),
            breadth=n_cn,
            actual_train_end_day=17123,
            storage_layout="dense",
            code_sha256="8" * 64,
            config_sha256="9" * 64,
            source_names=("sealed_v15_mode_a_cn",),
        ),
        epoch_days=days,
        gpu_neural={
            "prices": rng.normal(0.0, 1.0, size=(n_t, n_cn, 16)).astype(np.float32),
            "y_h4": rng.normal(0.0, 0.02, size=(n_t, n_cn, 4)).astype(np.float32),
            "valid_h4": np.ones((n_t, n_cn, 4), dtype=bool),
            "fm8_partition_ids": np.full((n_t, n_cn), 17, dtype=np.int64),
        },
        cpu_eval_tape={"mat_days_h4": mat_arr},
    )
    with pytest.raises(w3d.Wave3DSealError, match="V15B_MARKET_FM8_MISMATCH"):
        w3d.load_mode_a_splits_for_wave3d(
            w3d.Wave3DCampaignConfig(
                hardware_profile="rtx5050_8g",
                market="CN",
                data_source="v15b_slab",
                breadth=n_cn,
                v15b_path=cn_bad_fm8,
                sealed_root=tmp_path / "no_disk_fallback",
                out_dir=tmp_path / "cn_bad_out",
            )
        )


def test_07_us_n64_n256_zero_ulp_backward_compat_and_wave3c_seal(tmp_path: Path) -> None:
    """Wave 3C keeps US-only default seal & real US Top-256 preserves exact certified eval SHA."""
    w3c, w3d, _ = _load_runners()

    # Wave 3C default Discovery seal STILL rejects CN/CRYPTO without explicit opt-in
    with pytest.raises(ValueError, match="DISCOVERY_MARKET_SEAL_BREACH"):
        w3c.parse_wave3c_config(["--market", "CN", "--dry-run"])
    with pytest.raises(ValueError, match="DISCOVERY_MARKET_SEAL_BREACH"):
        w3c.parse_wave3c_config(["--market", "CRYPTO", "--dry-run"])

    # Opt-in --allow-confirmation-reserve unlocks CN & CRYPTO dry-run manifests cleanly
    cfg_cn = w3c.parse_wave3c_config(
        ["--market", "CN", "--allow-confirmation-reserve", "--dry-run"]
    )
    assert cfg_cn.dry_run is True
    assert cfg_cn.allow_confirmation_reserve is True
    man_cn = w3c.build_dry_run_manifest(cfg_cn)
    assert man_cn["market"] == "CN"
    assert man_cn["dry_run"] is True
    assert w3c.MARKET_EXCHANGE_VALUES["CN"] == ("SSE", "SZSE")
    assert w3c.MARKET_STORAGE_RELPATH["CN"] == "dataset_v14_complete/panels/CN"

    cfg_cr = w3c.parse_wave3c_config(
        ["--market", "CRYPTO", "--allow-confirmation-reserve", "--dry-run"]
    )
    assert cfg_cr.dry_run is True
    assert cfg_cr.allow_confirmation_reserve is True
    man_cr = w3c.build_dry_run_manifest(cfg_cr)
    assert man_cr["market"] == "CRYPTO"
    assert man_cr["dry_run"] is True
    assert w3c.MARKET_EXCHANGE_VALUES["CRYPTO"] == ("BINANCE_SPOT_UM",)
    assert w3c.MARKET_STORAGE_RELPATH["CRYPTO"] == "dataset_v14_complete/store/CRYPTO/modern"

    if not _has_real_sealed_corpus():
        pytest.skip(f"Sealed Mode-A corpus unavailable at {DEFAULT_SEALED_ROOT}")

    # Exact 0-ULP US Top-256 full-DEV eval_panel_sha256 identity check!
    cfg_us256 = w3d.Wave3DCampaignConfig(
        hardware_profile="rtx5050_8g",
        market="US",
        breadth=256,
        data_source="disk_panel",
        sealed_root=DEFAULT_SEALED_ROOT,
        max_train_sessions=60,
        max_dev_sessions=0,
        out_dir=tmp_path / "t07_us256_zero_ulp",
    )
    splits_us256, meta_us256 = w3d.load_mode_a_splits_for_wave3d(cfg_us256)
    dev_sha = _zero_pred_eval_sha(w3d, list(splits_us256["dev"]))
    assert dev_sha == US_TOP256_CERTIFIED_DEV_SHA256, (
        f"US Top-256 0-ULP regression! got={dev_sha} != {US_TOP256_CERTIFIED_DEV_SHA256}"
    )
    assert meta_us256["load_meta"]["provenance_receipt"]["active_fm8_codes"] == [17]


def test_08_wave3f_upstream_pins_and_multimarket_pure_stdlib_cli() -> None:
    """All 9/9 Wave 3F upstream SHA-256 pins verify exact & multi-market CLI is pure stdlib."""
    _, _, w3f = _load_runners()

    # 1. Verify ALL 9/9 upstream pins (including freshly updated run_wave3d) bit-exact
    assert len(w3f.WAVE3F_UPSTREAM_PINNED_SHA256) == 9
    for fname, exp_sha in w3f.WAVE3F_UPSTREAM_PINNED_SHA256.items():
        rec = w3f.verify_pinned_artifact(fname, exp_sha, fail_closed=True)
        assert rec["exists"] is True
        assert rec["sha256_matches_pinned"] is True

    w3d_disk_sha = hashlib.sha256(
        (REPO_ROOT / "scripts" / "run_wave3d_5family_mastery_campaign.py").read_bytes()
    ).hexdigest()
    assert (
        w3f.WAVE3F_UPSTREAM_PINNED_SHA256["run_wave3d_5family_mastery_campaign.py"] == w3d_disk_sha
    )

    # 2. Config validation & compat forwarding across US / CN / CRYPTO
    with pytest.raises(w3f.Wave3FSealError, match="UNSUPPORTED_MARKET"):
        w3f.Wave3FCampaignConfig(market="JP")

    cfg_cr_cap = w3f.Wave3FCampaignConfig(
        hardware_profile="g4_pro6000_96g",
        market="CRYPTO",
        breadth=512,
        allow_universe_cap=True,
        data_source="disk_panel",
    )
    compat = cfg_cr_cap.to_wave3d_compat_config()
    assert compat.market == "CRYPTO"
    assert compat.source_names == ("sealed_v15_mode_a_crypto",)
    assert compat.allow_universe_cap is True

    # 3. Cold pure-stdlib subprocess checking US/CN/CRYPTO parsing + 0 torch/numpy + <= 45 MiB RSS
    probe_code = "\n".join(
        [
            "import json, sys",
            f"sys.path.insert(0, {str(REPO_ROOT / 'scripts')!r})",
            f"sys.path.insert(0, {str(REPO_ROOT / 'src')!r})",
            "import run_wave3f_5family_predictive_breakthrough_campaign as w3f",
            "out = {}",
            (
                "for mkt, b, prof in ("
                "('US', 1024, 'g4_pro6000_96g'), "
                "('CN', 1024, 'g4_pro6000_96g'), "
                "('CRYPTO', 256, 'rtx5050_8g')):"
            ),
            (
                "    cfg, dry = w3f.parse_wave3f_config("
                "['--market', mkt, '--breadth', str(b), '--hardware-profile', prof, '--dry-run'])"
            ),
            (
                "    out[mkt] = {'market': cfg.market, 'breadth': cfg.breadth, "
                "'source_names': list(cfg.source_names), 'dry': dry}"
            ),
            "out['torch_loaded'] = 'torch' in sys.modules",
            "out['numpy_loaded'] = 'numpy' in sys.modules",
            "out['rss_mib'] = round(w3f._current_rss_mib(), 3)",
            "print(json.dumps(out))",
        ]
    )
    proc = subprocess.run(
        [sys.executable, "-W", "error", "-c", probe_code],
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(proc.stdout)
    assert payload["torch_loaded"] is False
    assert payload["numpy_loaded"] is False
    assert float(payload["rss_mib"]) <= 45.0
    assert payload["US"] == {
        "market": "US",
        "breadth": 1024,
        "source_names": ["sealed_v15_mode_a_us"],
        "dry": True,
    }
    assert payload["CN"] == {
        "market": "CN",
        "breadth": 1024,
        "source_names": ["sealed_v15_mode_a_cn"],
        "dry": True,
    }
    assert payload["CRYPTO"] == {
        "market": "CRYPTO",
        "breadth": 256,
        "source_names": ["sealed_v15_mode_a_crypto"],
        "dry": True,
    }

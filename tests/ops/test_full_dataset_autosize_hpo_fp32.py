"""CPU-only verification suite for Wave-7H Uncapped Full-Dataset `muP` Auto-Sizing + Micro-HPO.

Verifies:
  1. Complete 19-model coverage (`F1..F5`, `3MEM_M5/M7/M8`, 6 Frontier Variations including
     `F5_apex_noise_disentangled` & `F5_apex_ultimate_sota`, and all 5 Wave-7F Interloop
     variants `F1_interloop..F5_apex_interloop`) sharing ONE immutable `dataset_sha256`.
  2. Uncapped `D` auto-boundary expansion past `1536 -> 1792 -> 2048` when upper edge improves
     `val_composite` by `>= +1%` and fits VRAM (`<= 84.0 GB / 96.0 GB`).
  3. Zero fixed `D`: compact family stays compact (e.g. `D=384`) when smaller width wins on `val`.
  4. Small-Window vs Full-Dataset Optimal-Size Transfer Guard:
     - `validate_full_history_depth` rejects short 2-4y windows when `require_full_history=True`.
     - `audit_partial_vs_full_history_size_shift` detects upward `D*` shift (`512 -> 1024+`) on
       full history and records it cleanly in `locked_full_dataset_manifest_{US,CN}.json`.
  5. Wide-model (`D >= 768..2048`) automatic `gradient_checkpointing=True` +
     `ZeroCopySessionStore` streaming guard staying strictly `<= 84.0 GB / 96.0 GB` on `sm_120`.
  6. Phase-B micro-HPO tunes ALL requested knobs (`lr, wd, L, TabM K, MoE E, interloop K <= 3,
     recency_half_life, noise_deadzone_w, w_crps, w_churn, asam_rho`) strictly at full-dataset
     `D*` with `±15%` anti-cliff pass/fail detection.
  7. Structural `0%` `eval` leakage proof: mutating `splits["eval"]` massively produces bit-exact
     identical `D*`, `L*`, `base_lr`, and `val_composite_best`.
  8. Hard `gross_floor >= 0.65`, pre-2024 `< 19723` seal, FM-8 isolation, `interloop K <= 3`,
     and real end-to-end synthetic CPU smoke (`--smoke-synthetic`).
"""

from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path
from typing import Any

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
AUTOSIZE_PATH = REPO_ROOT / "scripts" / "full_dataset_autosize_hpo_fp32.py"
STAGE6_PATH = REPO_ROOT / "scripts" / "train_and_certify_5families_fp32.py"


def _load_autosize() -> Any:
    spec = importlib.util.spec_from_file_location("full_dataset_autosize_hpo_fp32", AUTOSIZE_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _make_light_splits(
    *,
    market: str = "US",
    n_train: int = 30,
    n_val: int = 6,
    n_cal: int = 4,
    n_eval: int = 6,
    n_assets: int = 16,
    eval_poison: float = 0.0,
    gap_days: int = 3,
) -> dict[str, Any]:
    """Build lightweight strictly pre-2024 chronological split dicts with purge+embargo gaps."""
    base_day = 15000  # ~2011, strictly < 19723

    def _mk(start_day: int, count: int, poison: float = 0.0) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for k in range(count):
            day = start_day + k
            p = torch.full((n_assets, 4), float(k + 1) + poison, dtype=torch.float32)
            out.append({"day_int": torch.tensor([day], dtype=torch.int64), "prices": p})
        return out

    g = max(0, int(gap_days))
    tr_lo = base_day
    va_lo = tr_lo + n_train + g
    ca_lo = va_lo + n_val + g
    ev_lo = ca_lo + n_cal + g
    tr = _mk(tr_lo, n_train)
    va = _mk(va_lo, n_val)
    ca = _mk(ca_lo, n_cal)
    ev = _mk(ev_lo, n_eval, poison=eval_poison)
    return {
        "market": market,
        "train": tr,
        "val": va,
        "cal": ca,
        "eval": ev,
        "dims": {"d3_noise_purity": 49, "modalities": 5},
    }


def test_complete_29_model_registry_aliases_and_shared_sha256(tmp_path: Path) -> None:
    mod = _load_autosize()
    assert len(mod.ALL_AUTOSIZE_CHAMPION_IDS) == 37
    assert len(mod.CONSCIOUS_VARIATIONS) == 5
    assert len(mod.GAUGE_VARIATIONS) == 5
    assert len(mod.APEX_SYNTHESIS_VARIATIONS) == 6
    assert mod.OMNI_5FAM_VARIATIONS == ("MARS_TITAN_OMNI_5FAM_APEX",)
    assert set(mod.ALL_AUTOSIZE_CHAMPION_IDS) == set(mod.DEFAULT_FAMILY_LADDERS.keys())
    # Exact parity with Stage-6 EXTENDED_CHAMPION_ORDER (37 total models!)
    assert set(mod.ALL_AUTOSIZE_CHAMPION_IDS) == set(mod.tc.EXTENDED_CHAMPION_ORDER)

    # Every family ladder starts at 256..1536 including 640 (ZERO artificial cap at 1024!)
    for cid, lad in mod.DEFAULT_FAMILY_LADDERS.items():
        assert lad["widths"] == (256, 384, 512, 640, 768, 1024, 1280, 1536), cid
        assert all(1 <= k <= 3 for k in lad["interloop_k"]), cid

    # Aliases & group tokens resolve cleanly
    assert mod.canonicalize_champion_id("F5_apex_agentic") == "F5_super_champ"
    assert mod.canonicalize_champion_id("F5_conscious") == "F5_apex_conscious"
    assert mod.canonicalize_champion_id("F5_gauge") == "F5_apex_gauge"
    assert mod.canonicalize_champion_id("OMNI_5FAM_APEX") == "MARS_TITAN_OMNI_5FAM_APEX"
    assert mod.canonicalize_champion_id("3MEM_M5") == "3MEM_M5_baseline"
    assert mod.canonicalize_champion_id("3MEM_M7") == "3MEM_M7_crown"
    assert mod.canonicalize_champion_id("3MEM_M8") == "3MEM_M8_super_crown"
    assert mod.resolve_champion_list("ALL_EXTENDED") == mod.ALL_AUTOSIZE_CHAMPION_IDS
    assert mod.resolve_champion_list("ALL_37") == mod.ALL_AUTOSIZE_CHAMPION_IDS
    assert mod.resolve_champion_list("ALL_36") == mod.ALL_AUTOSIZE_CHAMPION_IDS
    assert mod.resolve_champion_list("ALL_29") == mod.ALL_AUTOSIZE_CHAMPION_IDS
    assert mod.resolve_champion_list("CONSCIOUS") == mod.CONSCIOUS_VARIATIONS
    assert mod.resolve_champion_list("GAUGE") == mod.GAUGE_VARIATIONS
    assert mod.resolve_champion_list("APEX_SYNTHESIS") == mod.APEX_SYNTHESIS_VARIATIONS
    assert mod.resolve_champion_list("OMNI") == mod.OMNI_5FAM_VARIATIONS

    # Run all 29 models on the EXACT SAME immutable dataset_sha256 via deterministic val hook
    splits = _make_light_splits(market="US", n_train=24, n_val=6, n_cal=4, n_eval=6)
    fp = mod.compute_shared_dataset_fingerprint(splits, market="US", regime="US_2013")
    bw = mod.build_blackwell_profile("sm_120", precision="fp32_strict")
    ledger = tmp_path / "all29.jsonl.gz"
    journal = tmp_path / "all29_optuna.log"
    done_map: dict[str, dict[str, Any]] = {}

    def _hook(cfg: dict[str, Any]) -> dict[str, Any]:
        # Compact models peak at D=384, frontier/interloop/conscious/gauge peak at D=1024
        d = int(cfg["D"])
        target_d = 384 if cfg["champion_id"].startswith("3MEM_") else 1024
        score = 0.08 - 0.02 * abs(math.log2(d / target_d))
        return {"val_rank_ic": score, "val_icir": 0.6, "val_crps": 0.01, "val_nan_count": 0}

    results: dict[str, Any] = {}
    for cid in mod.ALL_AUTOSIZE_CHAMPION_IDS:
        lad = mod.DEFAULT_FAMILY_LADDERS[cid]
        results[cid] = mod.run_autosize_and_micro_hpo_for_champion(
            champion_id=cid,
            regime="US_2013",
            splits=splits,
            fingerprint=fp,
            bw_profile=bw,
            device_str="cpu",
            widths=lad["widths"],
            expand_step=256,
            expand_rel_gain=0.01,
            max_auto_expansions=-1,
            layers_grid=lad["layers"],
            tabm_k=16,
            num_experts=8,
            epochs=1,
            stop_mode="fixed",
            seed=42,
            hpo_trials=2,
            enable_negative_aware=True,
            enable_wave7_noise_rejection=True,
            enable_interloop=True,
            enable_consciousness=True,
            enable_riemannian_gauge=True,
            usable_vram_gb=84.0,
            n_assets_ref=4213,
            work_dir=tmp_path / "work" / cid,
            journal_path=journal,
            ledger_gz=ledger,
            done_map=done_map,
            run_partial_transfer_audit=False,
            candidate_eval_fn=_hook,
        )
        assert results[cid]["dataset_sha256"] == fp.dataset_sha256

    manifest = mod.build_locked_manifest(
        fingerprint=fp,
        hardware_target="sm_120",
        precision="fp32_strict",
        champion_results=results,
        enable_noise_purity=True,
        enable_wave7_noise_rejection=True,
        enable_interloop=True,
        enable_consciousness=True,
        enable_riemannian_gauge=True,
        gross_floor=0.65,
    )
    assert manifest["dataset_sha256"] == fp.dataset_sha256
    assert manifest["wave8b_consciousness_enabled"] is True
    assert manifest["wave8d_riemannian_gauge_enabled"] is True
    assert set(manifest["US"]["families"].keys()) == set(mod.ALL_AUTOSIZE_CHAMPION_IDS)
    assert manifest["US"]["families"]["3MEM_M5_baseline"]["hidden_dim"] == 384
    assert manifest["US"]["families"]["F5_apex_ultimate_sota"]["hidden_dim"] == 1024
    assert manifest["US"]["families"]["F5_apex_interloop"]["enable_interloop"] is True
    assert manifest["US"]["families"]["F5_apex_conscious"]["enable_consciousness"] is True
    assert manifest["US"]["families"]["F5_apex_gauge"]["enable_riemannian_gauge"] is True
    # P1-3 regression: pure base families MUST NOT be wrapped into interloop/conscious/gauge!
    for base_cid in mod.BASE_5_FAMILIES:
        fam_entry = manifest["US"]["families"][base_cid]
        assert fam_entry["enable_interloop"] is False, base_cid
        assert fam_entry["enable_consciousness"] is False, base_cid
        assert fam_entry["enable_riemannian_gauge"] is False, base_cid
    for il_cid in mod.INTERLOOP_VARIATIONS:
        assert manifest["US"]["families"][il_cid]["enable_interloop"] is True, il_cid
        assert manifest["US"]["families"][il_cid]["enable_consciousness"] is False, il_cid
        assert manifest["US"]["families"][il_cid]["enable_riemannian_gauge"] is False, il_cid
    for con_cid in mod.CONSCIOUS_VARIATIONS:
        assert manifest["US"]["families"][con_cid]["enable_consciousness"] is True, con_cid
        assert manifest["US"]["families"][con_cid]["enable_interloop"] is False, con_cid
        assert manifest["US"]["families"][con_cid]["enable_riemannian_gauge"] is False, con_cid
    for gau_cid in mod.GAUGE_VARIATIONS:
        assert manifest["US"]["families"][gau_cid]["enable_riemannian_gauge"] is True, gau_cid
        assert manifest["US"]["families"][gau_cid]["enable_interloop"] is False, gau_cid
        assert manifest["US"]["families"][gau_cid]["enable_consciousness"] is False, gau_cid

    # innovations_off forces ALL Wave-7/Wave-8 toggles strictly OFF in locked manifest
    manifest_off = mod.build_locked_manifest(
        fingerprint=fp,
        hardware_target="sm_120",
        precision="fp32_strict",
        champion_results=results,
        enable_noise_purity=True,
        enable_wave7_noise_rejection=True,
        enable_interloop=True,
        enable_consciousness=True,
        enable_riemannian_gauge=True,
        innovations_off=True,
        gross_floor=0.65,
    )
    assert manifest_off["wave7f_interloop_enabled"] is False
    assert manifest_off["wave8b_consciousness_enabled"] is False
    assert manifest_off["wave8d_riemannian_gauge_enabled"] is False
    assert manifest_off["master_v8_enabled"] is False
    assert manifest_off["master_v8_sha256"] is None
    assert manifest_off["US"]["families"]["F5_apex_conscious"]["enable_consciousness"] is False
    assert manifest_off["US"]["families"]["F5_apex_gauge"]["enable_riemannian_gauge"] is False


def test_uncapped_auto_expansion_past_1536_to_1792_2048_and_compact_stays_384(
    tmp_path: Path,
) -> None:
    mod = _load_autosize()
    splits = _make_light_splits(market="US", n_train=24)
    fp = mod.compute_shared_dataset_fingerprint(splits, market="US", regime="US_2013")
    bw = mod.build_blackwell_profile("sm_120", precision="fp32_strict")

    # 1) Uncapped auto-expansion: monotonically increasing up to D=2048, then plateaus at 2304
    def _wide_scaling_hook(cfg: dict[str, Any]) -> dict[str, Any]:
        d = int(cfg["D"])
        # Smooth >+1% relative gain at 1536 -> 1792 -> 2048, then tiny <0.2% drop at 2304
        curve = {
            256: 0.040,
            384: 0.048,
            512: 0.056,
            640: 0.064,
            768: 0.072,
            1024: 0.082,
            1280: 0.092,
            1536: 0.105,
            1792: 0.120,
            2048: 0.136,
            2304: 0.135,
        }
        ic = curve.get(d, 0.130)
        return {"val_rank_ic": ic, "val_icir": 0.5, "val_crps": 0.01, "val_nan_count": 0}

    res_wide = mod.run_autosize_and_micro_hpo_for_champion(
        champion_id="F5_apex_ultimate_sota",
        regime="US_2013",
        splits=splits,
        fingerprint=fp,
        bw_profile=bw,
        device_str="cpu",
        widths=mod.DEFAULT_WIDTH_LADDER,
        expand_step=256,
        expand_rel_gain=0.01,
        max_auto_expansions=-1,  # UNLIMITED (VRAM-bounded only!)
        layers_grid=(3, 4),
        tabm_k=16,
        num_experts=8,
        epochs=1,
        stop_mode="fixed",
        seed=42,
        hpo_trials=3,
        enable_negative_aware=True,
        enable_wave7_noise_rejection=True,
        enable_interloop=True,
        usable_vram_gb=84.0,
        n_assets_ref=4213,
        work_dir=tmp_path / "wide",
        journal_path=tmp_path / "wide_journal.log",
        ledger_gz=tmp_path / "wide_ledger.jsonl.gz",
        done_map={},
        run_partial_transfer_audit=False,
        candidate_eval_fn=_wide_scaling_hook,
    )
    assert 1792 in res_wide["widths_tested"]
    assert 2048 in res_wide["widths_tested"]
    assert res_wide["hidden_dim"] == 2048
    assert res_wide["auto_expansions_triggered"] >= 2
    assert res_wide["gradient_checkpointing"] is True
    assert res_wide["session_streaming_backend"] == "ZeroCopySessionStore"
    assert res_wide["est_total_vram_gb"] <= 84.0

    # 2) Zero fixed D: compact family genuinely peaking at D=384 stays compact (D=384!)
    def _compact_hook(cfg: dict[str, Any]) -> dict[str, Any]:
        d = int(cfg["D"])
        ic = 0.095 if d == 384 else (0.075 - 0.005 * abs(d - 384) / 256.0)
        return {"val_rank_ic": ic, "val_icir": 0.4, "val_crps": 0.01, "val_nan_count": 0}

    res_compact = mod.run_autosize_and_micro_hpo_for_champion(
        champion_id="F1_super_champ",
        regime="US_2013",
        splits=splits,
        fingerprint=fp,
        bw_profile=bw,
        device_str="cpu",
        widths=mod.DEFAULT_WIDTH_LADDER,
        expand_step=256,
        expand_rel_gain=0.01,
        max_auto_expansions=-1,
        layers_grid=(2, 4),
        tabm_k=16,
        num_experts=8,
        epochs=1,
        stop_mode="fixed",
        seed=42,
        hpo_trials=2,
        enable_negative_aware=True,
        usable_vram_gb=84.0,
        n_assets_ref=4213,
        work_dir=tmp_path / "compact",
        journal_path=tmp_path / "compact_journal.log",
        ledger_gz=tmp_path / "compact_ledger.jsonl.gz",
        done_map={},
        run_partial_transfer_audit=False,
        candidate_eval_fn=_compact_hook,
    )
    assert res_compact["hidden_dim"] == 384
    assert res_compact["auto_expansions_triggered"] == 0
    assert res_compact["gradient_checkpointing"] is False
    assert res_compact["est_total_vram_gb"] <= 84.0


def test_small_window_vs_full_history_transfer_guard_and_zero_eval_leakage(
    tmp_path: Path,
) -> None:
    mod = _load_autosize()
    splits_clean = _make_light_splits(market="US", n_train=30, eval_poison=0.0)
    splits_poisoned_eval = _make_light_splits(market="US", n_train=30, eval_poison=99999.0)
    fp = mod.compute_shared_dataset_fingerprint(splits_clean, market="US", regime="US_2013")
    bw = mod.build_blackwell_profile("sm_120", precision="fp32_strict")

    # 1) Small-window depth guard fails closed when require_full_history=True
    with pytest.raises(RuntimeError, match="SMALL-WINDOW LOCK VIOLATION"):
        mod.validate_full_history_depth(fp, max_train_sessions_arg=0, require_full_history=True)
    full_fp = mod.DatasetFingerprint(
        market="US",
        regime="US_2013",
        dataset_sha256="a" * 64,
        max_epoch_day=19720,
        pre_2024_sealed=True,
        n_train=5785,
        n_val=252,
        n_cal=120,
        n_eval=120,
        split_day_ranges={"train": (10957, 19357), "val": (19358, 19720)},
        dims={"d3_noise_purity": 49},
    )
    depth_ok = mod.validate_full_history_depth(full_fp, require_full_history=True)
    assert depth_ok["is_full_history_depth"] is True
    assert depth_ok["train_span_years"] >= 22.0
    # Even with full n_train, passing max_train_sessions_arg > 0 MUST fail closed
    with pytest.raises(RuntimeError, match="SMALL-WINDOW LOCK VIOLATION"):
        mod.validate_full_history_depth(
            full_fp, max_train_sessions_arg=756, require_full_history=True
        )

    # 2) Scaling-transfer audit: partial window peaks at D=512, full history shifts up to D=1280!
    # Also assert eval split is structurally stripped to val (ZERO eval leakage!)
    def _transfer_hook(cfg: dict[str, Any]) -> dict[str, Any]:
        # Verify eval tensors NEVER contain the poisoned eval payload
        ev_sess = cfg["splits"]["eval"]
        va_sess = cfg["splits"]["val"]
        assert len(ev_sess) == len(va_sess)
        assert torch.equal(ev_sess[0]["prices"], va_sess[0]["prices"])
        assert float(ev_sess[0]["prices"].max().item()) < 100.0

        d = int(cfg["D"])
        n_tr = int(cfg["n_train_probe"])
        # On short partial window (n_tr <= 12), D=512 peaks; on full history (n_tr >= 25), D=1280!
        opt_d = 512 if n_tr <= 12 else 1280
        ic = 0.11 - 0.025 * abs(math.log2(d / opt_d))
        # Subtle smooth bowl in lr/wd so anti-cliff ±15% passes cleanly
        lr_pen = 0.002 * abs(math.log(max(cfg["lr"], 1e-8) / 1.0e-3))
        return {"val_rank_ic": ic - lr_pen, "val_icir": 0.5, "val_crps": 0.01, "val_nan_count": 0}

    res_clean = mod.run_autosize_and_micro_hpo_for_champion(
        champion_id="F5_super_champ",
        regime="US_2013",
        splits=splits_clean,
        fingerprint=fp,
        bw_profile=bw,
        device_str="cpu",
        widths=mod.DEFAULT_WIDTH_LADDER,
        expand_step=256,
        expand_rel_gain=0.01,
        max_auto_expansions=-1,
        layers_grid=(3, 4),
        tabm_k=16,
        num_experts=8,
        epochs=1,
        stop_mode="fixed",
        seed=42,
        hpo_trials=4,
        enable_negative_aware=True,
        enable_wave7_noise_rejection=True,
        enable_interloop=True,
        usable_vram_gb=84.0,
        n_assets_ref=4213,
        work_dir=tmp_path / "clean",
        journal_path=tmp_path / "clean.log",
        ledger_gz=tmp_path / "clean.jsonl.gz",
        done_map={},
        run_partial_transfer_audit=True,
        partial_train_sessions=10,
        candidate_eval_fn=_transfer_hook,
    )
    sta = res_clean["scaling_transfer_audit"]
    assert sta is not None
    assert sta["partial_history_d_star"] == 512
    assert sta["full_history_d_star"] == 1280
    assert sta["shifted_upward_on_full_history"] is True
    assert sta["small_window_would_have_under_sized"] is True
    assert sta["size_shift_delta_d"] == 768
    assert sta["full_history_val_gain_over_partial_d"] > 0.0
    assert res_clean["anti_cliff_15pct_passed"] is True
    assert 1 <= res_clean["interloop_k"] <= 3
    assert "noise_deadzone_w" in res_clean and "w_crps" in res_clean
    assert "w_churn" in res_clean and "asam_rho" in res_clean

    # Run again with massively poisoned eval -> BIT-EXACT identical selection!
    res_poison = mod.run_autosize_and_micro_hpo_for_champion(
        champion_id="F5_super_champ",
        regime="US_2013",
        splits=splits_poisoned_eval,
        fingerprint=fp,
        bw_profile=bw,
        device_str="cpu",
        widths=mod.DEFAULT_WIDTH_LADDER,
        expand_step=256,
        expand_rel_gain=0.01,
        max_auto_expansions=-1,
        layers_grid=(3, 4),
        tabm_k=16,
        num_experts=8,
        epochs=1,
        stop_mode="fixed",
        seed=42,
        hpo_trials=4,
        enable_negative_aware=True,
        enable_wave7_noise_rejection=True,
        enable_interloop=True,
        usable_vram_gb=84.0,
        n_assets_ref=4213,
        work_dir=tmp_path / "poison",
        journal_path=tmp_path / "poison.log",
        ledger_gz=tmp_path / "poison.jsonl.gz",
        done_map={},
        run_partial_transfer_audit=True,
        partial_train_sessions=10,
        candidate_eval_fn=_transfer_hook,
    )
    assert res_poison["hidden_dim"] == res_clean["hidden_dim"]
    assert res_poison["backbone_layers"] == res_clean["backbone_layers"]
    assert res_poison["base_lr"] == res_clean["base_lr"]
    assert res_poison["val_composite_best"] == res_clean["val_composite_best"]


def test_vram_guard_anti_cliff_failure_gross_floor_and_seal_guards(tmp_path: Path) -> None:
    mod = _load_autosize()

    # 1) D >= 768..2048 auto gradient_checkpointing + ZeroCopySessionStore <= 84.0 GB / 96.0 GB
    for mkt, n_ass in (("US", 4213), ("US", 6000), ("CN", 810)):
        for d_val in (256, 384, 512, 640, 768, 1024, 1280, 1536, 1792, 2048):
            vg = mod.compute_autosize_vram_guard(
                hidden_dim=d_val,
                backbone_layers=4,
                tabm_k=16,
                num_experts=12,
                n_assets=n_ass,
                market=mkt,
                usable_vram_gb=84.0,
                hardware_target="sm_120",
            )
            assert vg["fits_vram_guard"] is True, (mkt, n_ass, d_val, vg)
            assert vg["est_total_vram_gb"] <= 84.0
            if d_val >= 768:
                assert vg["gradient_checkpointing"] is True
                assert vg["session_streaming_backend"] == "ZeroCopySessionStore"
                assert vg["gpu_preload_sessions"] is False

    # 2) Anti-cliff ±15% MUST fail when perturbation collapses val_composite
    splits = _make_light_splits(market="US", n_train=16)
    fp = mod.compute_shared_dataset_fingerprint(splits, market="US", regime="US_2013")
    bw = mod.build_blackwell_profile("sm_120", precision="fp32_strict")

    def _cliff_hook(cfg: dict[str, Any]) -> dict[str, Any]:
        # Sharp razor cliff: crashes when lr deviates by >= 10% from 1.0e-3!
        is_cliff = abs(cfg["lr"] - 1.0e-3) > 0.05e-3
        ic = 0.01 if is_cliff else 0.12
        return {"val_rank_ic": ic, "val_icir": 0.5, "val_crps": 0.01, "val_nan_count": 0}

    res_cliff = mod.run_autosize_and_micro_hpo_for_champion(
        champion_id="F1_super_champ",
        regime="US_2013",
        splits=splits,
        fingerprint=fp,
        bw_profile=bw,
        device_str="cpu",
        widths=(256, 384),
        expand_step=128,
        expand_rel_gain=0.5,
        max_auto_expansions=0,
        layers_grid=(2,),
        tabm_k=16,
        num_experts=8,
        epochs=1,
        stop_mode="fixed",
        seed=42,
        hpo_trials=0,
        enable_negative_aware=True,
        usable_vram_gb=84.0,
        n_assets_ref=4213,
        work_dir=tmp_path / "cliff",
        journal_path=tmp_path / "cliff.log",
        ledger_gz=tmp_path / "cliff.jsonl.gz",
        done_map={},
        run_partial_transfer_audit=False,
        candidate_eval_fn=_cliff_hook,
    )
    assert res_cliff["anti_cliff_15pct_passed"] is False
    assert res_cliff["anti_cliff_max_drop"] > 0.05

    # 3) Hard gross_floor >= 0.65 (incl. --smoke-synthetic CLI) & interloop_k <= 3 fail closed
    for bad_gf in (0.10, 0.64, 1.05):
        with pytest.raises(ValueError, match="gross_floor"):
            mod.build_locked_manifest(
                fingerprint=fp,
                hardware_target="sm_120",
                precision="fp32_strict",
                champion_results={},
                gross_floor=bad_gf,
            )
    with pytest.raises(ValueError, match="gross-floor"):
        mod.main(["--smoke-synthetic", "--device", "cpu", "--gross-floor", "0.50"])
    with pytest.raises(ValueError, match="interloop_k"):
        mod._eval_candidate_val_only(
            champion_id="F1_interloop",
            regime="US_2013",
            splits=splits,
            fingerprint=fp,
            bw_profile=bw,
            device_str="cpu",
            hidden_dim=256,
            backbone_layers=2,
            tabm_k=16,
            num_experts=8,
            interloop_k=4,
            base_lr=1e-3,
            weight_decay=1e-2,
            recency_half_life=None,
            epochs=1,
            stop_mode="fixed",
            seed=42,
            enable_negative_aware=True,
            scratch_dir=tmp_path,
            ledger_gz=tmp_path / "bad_il.jsonl.gz",
            done_map={},
            phase="test",
            usable_vram_gb=84.0,
            n_assets_ref=4213,
        )

    # 4) Pre-2024 holdout seal rejects epoch_day >= 19723 & FM-8 rejects invalid markets
    bad_splits = _make_light_splits(market="US", n_train=6)
    bad_splits["eval"][-1]["day_int"] = torch.tensor([19723], dtype=torch.int64)
    with pytest.raises(RuntimeError, match="HOLD-OUT SEAL VIOLATION"):
        mod.compute_shared_dataset_fingerprint(bad_splits, market="US", regime="US_2013")
    with pytest.raises(ValueError, match="FM-8"):
        mod.compute_shared_dataset_fingerprint(splits, market="EU", regime="EU_2013")


def test_real_end_to_end_cpu_smoke_synthetic() -> None:
    mod = _load_autosize()
    assert mod.main(["--smoke-synthetic", "--device", "cpu"]) == 0


def test_wave7j_external_multimodal_dir_seal_fm8_and_sha_binding(tmp_path: Path) -> None:
    import json

    mod = _load_autosize()
    ext_root = tmp_path / "ext_mm"
    (ext_root / "US").mkdir(parents=True)
    man_us = ext_root / "US" / "external_multimodal_manifest_US.json"
    man_us.write_text(
        json.dumps(
            {
                "market": "US",
                "max_epoch_day": 19720,
                "gates_passed": True,
                "dataset_sha256": "deadbeef" * 8,
            }
        ),
        encoding="utf-8",
    )
    meta = mod._load_and_verify_external_multimodal_meta(ext_root, market="US")
    assert meta is not None and meta["dataset_sha256"] == "deadbeef" * 8

    # Shared dataset fingerprint changes deterministically when bound to external_multimodal_sha256
    splits = _make_light_splits(market="US", n_train=10)
    fp_base = mod.compute_shared_dataset_fingerprint(splits, market="US", regime="US_2013")
    fp_ext = mod.compute_shared_dataset_fingerprint(
        splits,
        market="US",
        regime="US_2013",
        external_multimodal_sha256=meta["dataset_sha256"],
    )
    assert fp_ext.dataset_sha256 != fp_base.dataset_sha256
    locked = mod.build_locked_manifest(
        fingerprint=fp_ext,
        hardware_target="sm_120",
        precision="fp32_strict",
        champion_results={},
        external_multimodal_meta=meta,
    )
    assert locked["external_multimodal_enabled"] is True
    assert locked["external_multimodal_sha256"] == "deadbeef" * 8

    # FM-8 market mismatch, missing dir, missing market/max_epoch_day, <2024 seal & gates fail
    with pytest.raises(ValueError, match="FM-8"):
        mod._load_and_verify_external_multimodal_meta(ext_root / "US", market="CN")
    with pytest.raises(FileNotFoundError):
        mod._load_and_verify_external_multimodal_meta(tmp_path / "missing_ext", market="US")
    man_us.write_text(
        json.dumps({"max_epoch_day": 19720, "gates_passed": True}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="FM-8"):
        mod._load_and_verify_external_multimodal_meta(ext_root, market="US")
    man_us.write_text(
        json.dumps({"market": "US", "gates_passed": True}),
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="HOLD-OUT SEAL VIOLATION"):
        mod._load_and_verify_external_multimodal_meta(ext_root, market="US")
    man_us.write_text(
        json.dumps({"market": "US", "max_epoch_day": 19723, "gates_passed": True}),
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="HOLD-OUT SEAL VIOLATION"):
        mod._load_and_verify_external_multimodal_meta(ext_root, market="US")
    man_us.write_text(
        json.dumps({"market": "US", "max_epoch_day": 19720, "gates_passed": False}),
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="failed prefit gates"):
        mod._load_and_verify_external_multimodal_meta(ext_root, market="US")


def test_redteam_661_p0_1_micro_hpo_perturbation_vram_ckpt_d3_memmap_and_purge_embargo(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import inspect
    import json

    import numpy as np

    mod = _load_autosize()
    bw = mod.build_blackwell_profile("sm_121", precision="fp32_strict")

    # 1) P0-1B: estimate_fp32_vram_gb MUST NEVER discount when gradient_checkpointing=False,
    #    and when True MUST discount ONLY activations by Wave-7I 0.547x (NOT weights/AdamW!)
    assert mod.SELECTIVE_CKPT_ACT_FACTOR == pytest.approx(0.547, abs=1e-6)
    for d_val in (768, 1024, 1536, 2048):
        v_off = mod.estimate_fp32_vram_gb(
            hidden_dim=d_val,
            backbone_layers=4,
            tabm_k=16,
            num_experts=8,
            n_assets=4213,
            gradient_checkpointing=False,
        )
        v_on = mod.estimate_fp32_vram_gb(
            hidden_dim=d_val,
            backbone_layers=4,
            tabm_k=16,
            num_experts=8,
            n_assets=4213,
            gradient_checkpointing=True,
        )
        assert v_off > v_on, f"Fake discount leaked into gradient_checkpointing=False at D={d_val}"
        # Verify exact analytical Master v9 formula: ONLY act_gb scaled by 0.547, weights+AdamW 1x!
        p_dim = 215.0
        params_c = (
            (24.0 * 4 + 6.0 * 8) * float(d_val * d_val)
            + (4.0 + 0.5 * 16.0) * p_dim * float(d_val)
            + 6.0e6
        )
        param_opt_gb = (16.0 * params_c) / float(1024**3)
        act_raw = (
            4213.0 * float(d_val) * 4.0 * (180.0 + 3.5 * 16.0) * 4.0
            + 4213.0 * p_dim * 16.0 * 4.0
        ) / float(1024**3)
        assert v_off == round((2.2 + act_raw + param_opt_gb) * 1.25, 2)
        assert v_on == round((2.2 + act_raw * 0.547 + param_opt_gb) * 1.25, 2)

        vg = mod.compute_autosize_vram_guard(
            hidden_dim=d_val,
            backbone_layers=4,
            tabm_k=16,
            num_experts=8,
            n_assets=4213,
            market="US",
            usable_vram_gb=84.0,
            hardware_target="sm_120",
        )
        assert vg["raw_uncheckpointed_vram_gb"] == v_off
        assert vg["est_peak_vram_gb"] == v_on
        assert vg["raw_uncheckpointed_vram_gb"] > vg["est_peak_vram_gb"]

    # 2) P0-1C (Purge + Embargo enforcement): 1-day adjacent splits MUST FAIL CLOSED!
    adj_splits = _make_light_splits(market="US", n_train=10, n_val=4, n_cal=4, n_eval=4, gap_days=0)
    with pytest.raises(RuntimeError, match="PURGE/EMBARGO"):
        mod.compute_shared_dataset_fingerprint(adj_splits, market="US", regime="US_2013")
    # Explicit label_horizon=5, embargo_days=2 requires lo_d > prev_hi + 7 (gap_days >= 7)
    tight_splits = _make_light_splits(
        market="US", n_train=10, n_val=4, n_cal=4, n_eval=4, gap_days=6
    )
    with pytest.raises(RuntimeError, match="PURGE/EMBARGO"):
        mod.compute_shared_dataset_fingerprint(
            tight_splits, market="US", regime="US_2013", label_horizon=5, embargo_days=2
        )
    ok_splits = _make_light_splits(market="US", n_train=10, n_val=4, n_cal=4, n_eval=4, gap_days=7)
    fp_ok = mod.compute_shared_dataset_fingerprint(
        ok_splits, market="US", regime="US_2013", label_horizon=5, embargo_days=2
    )
    assert fp_ok.purge_days == 5 and fp_ok.embargo_days == 2

    # 3) P0-1C: Full-history .npy memmap load + external fusion (ZERO load_regime_splits_ro!)
    from mars_titan.data.dataset_enrichment_v2_full import ENRICHED_V2_FULL_NAMES

    rng = np.random.default_rng(123)
    t_len, n_ass = 80, 12
    f_d3 = len(ENRICHED_V2_FULL_NAMES)
    f_np = 16
    epochs = np.arange(18000, 18000 + t_len * 2, 2, dtype=np.int32)  # strictly < 19723
    dates_arr = np.asarray([f"2020-01-{(i % 28) + 1:02d}" for i in range(t_len)], dtype="U10")
    tickers = [f"TKR_{i:03d}" for i in range(n_ass)]

    d3_dir = tmp_path / "d3_memmap"
    d3_dir.mkdir(parents=True)
    d3_arr = rng.normal(0.0, 0.02, size=(t_len, n_ass, f_d3)).astype(np.float32)
    np_arr = rng.normal(0.0, 0.5, size=(t_len, n_ass, f_np)).astype(np.float32)
    np.save(d3_dir / "enriched_v2_full_US_fp32.npy", d3_arr)
    np.save(d3_dir / "noise_purity_US_fp32.npy", np_arr)
    np.savez(
        d3_dir / "universe_index_US.npz",
        session_epochs=epochs,
        session_dates=dates_arr,
        tickers=np.asarray(tickers, dtype="U32"),
        market=np.asarray("US", dtype="U4"),
    )
    d3_man_path = d3_dir / "manifest.json"
    d3_man_path.write_text(
        json.dumps(
            {
                "market": "US",
                "n_sessions": t_len,
                "n_assets": n_ass,
                "n_features": f_d3,
                "feature_names": list(ENRICHED_V2_FULL_NAMES),
                "memmap_file": "enriched_v2_full_US_fp32.npy",
                "universe_index_file": "universe_index_US.npz",
                "noise_purity_enabled": True,
                "noise_purity_schema_version": "noise_purity_sota_v1",
                "noise_purity_memmap_file": "noise_purity_US_fp32.npy",
                "noise_purity_n_features": f_np,
                "max_epoch_day": int(epochs[-1]),
                "dataset_sha256": "11" * 32,
                "gates_passed": True,
            }
        ),
        encoding="utf-8",
    )

    ext_dir = tmp_path / "ext_mm" / "US"
    ext_dir.mkdir(parents=True)
    reg_arr = np.full((t_len, 28), 0.75, dtype=np.float32)
    ass_arr = np.full((t_len, n_ass, 12), -0.25, dtype=np.float32)
    np.save(ext_dir / "external_regime_US_fp32.npy", reg_arr)
    np.save(ext_dir / "external_asset_US_fp32.npy", ass_arr)
    np.savez(
        ext_dir / "universe_index_US.npz",
        session_epochs=epochs,
        session_dates=dates_arr,
        tickers=np.asarray(tickers, dtype="U32"),
    )
    (ext_dir / "external_multimodal_manifest_US.json").write_text(
        json.dumps(
            {
                "market": "US",
                "max_epoch_day": int(epochs[-1]),
                "gates_passed": True,
                "dataset_sha256": "22" * 32,
                "regime_memmap_file": "external_regime_US_fp32.npy",
                "asset_memmap_file": "external_asset_US_fp32.npy",
                "universe_index_file": "universe_index_US.npz",
                "regime_feature_names": [f"reg_{i}" for i in range(28)],
                "asset_feature_names": [f"ass_{i}" for i in range(12)],
            }
        ),
        encoding="utf-8",
    )

    # Prove load_full_history_splits_from_d3_manifest NEVER touches tc.load_regime_splits_ro!
    def _forbid_ro(*_a: Any, **_kw: Any) -> Any:
        raise AssertionError("MUST NOT call tc.load_regime_splits_ro when --d3-manifest is given!")

    with monkeypatch.context() as mp:
        mp.setattr(mod.tc, "load_regime_splits_ro", _forbid_ro)
        sp_no_ext, _, _ = mod.load_full_history_splits_from_d3_manifest(
            d3_man_path,
            market="US",
            expect_noise_purity=True,
            external_multimodal_dir=None,
            label_horizon=5,
            purge_days=5,
            embargo_days=5,
        )
        sp_with_ext, d3_meta_l, ext_meta_l = mod.load_full_history_splits_from_d3_manifest(
            d3_man_path,
            market="US",
            expect_noise_purity=True,
            external_multimodal_dir=tmp_path / "ext_mm",
            label_horizon=5,
            purge_days=5,
            embargo_days=5,
        )
    assert d3_meta_l["dataset_sha256"] == "11" * 32
    assert ext_meta_l is not None and ext_meta_l["dataset_sha256"] == "22" * 32
    assert sp_no_ext["dims"]["physics_dim"] == f_d3 + f_np
    assert sp_with_ext["dims"]["physics_dim"] == f_d3 + f_np + 28 + 12
    assert sp_with_ext["dims"]["macro_dim"] == 4 + 28
    # Verify actual fused values appear in session tensors (not just hashed!)
    s0_ext = sp_with_ext["train"][0]
    reg_slice = s0_ext["physics_v4"][:, f_d3 + f_np : f_d3 + f_np + 28]
    assert torch.allclose(reg_slice, torch.full((n_ass, 28), 0.75))
    assert torch.allclose(s0_ext["physics_v4"][:, -12:], torch.full((n_ass, 12), -0.25))
    fp_d3 = mod.compute_shared_dataset_fingerprint(
        sp_with_ext,
        market="US",
        regime="US_FULL_HISTORY",
        external_multimodal_sha256=ext_meta_l["dataset_sha256"],
        label_horizon=5,
        purge_days=5,
        embargo_days=5,
    )
    assert fp_d3.pre_2024_sealed is True
    # Strict purge+embargo gap verified across ALL split boundaries!
    for prev_k, next_k in (("train", "val"), ("val", "cal"), ("cal", "eval")):
        assert fp_d3.split_day_ranges[next_k][0] > fp_d3.split_day_ranges[prev_k][1] + 10

    # 4) P0-1A: ALL 6 kwargs (5 Micro-HPO axes + gradient_checkpointing) forwarded as REAL kwargs
    #    AND live perturbation sensitivity against REAL tc.run_super_champion_trial (ZERO no-ops!)
    sig_params = set(inspect.signature(mod.tc.run_super_champion_trial).parameters.keys())
    for req_kw in (
        "gradient_checkpointing",
        "interloop_k",
        "noise_deadzone_w",
        "w_crps",
        "w_churn",
        "asam_rho",
    ):
        assert req_kw in sig_params, f"Missing kwarg {req_kw!r} in run_super_champion_trial"

    captured_calls: list[dict[str, Any]] = []
    real_trial_fn = mod.tc.run_super_champion_trial

    def _spy_trial(*args: Any, **kwargs: Any) -> dict[str, Any]:
        captured_calls.append(dict(kwargs))
        return {"val_rank_ic": 0.05, "val_icir": 0.4, "val_crps": 0.02, "val_nan_count": 0}

    with monkeypatch.context() as mp:
        mp.setattr(mod.tc, "run_super_champion_trial", _spy_trial)
        mod._eval_candidate_val_only(
            champion_id="F1_interloop",
            regime="US_2013",
            splits=ok_splits,
            fingerprint=fp_ok,
            bw_profile=bw,
            device_str="cpu",
            hidden_dim=768,
            backbone_layers=2,
            tabm_k=8,
            num_experts=8,
            interloop_k=3,
            base_lr=1e-3,
            weight_decay=1e-2,
            recency_half_life=None,
            noise_deadzone_w=0.35,
            w_crps=4.5,
            w_churn=0.05,
            asam_rho=0.04,
            epochs=1,
            stop_mode="fixed",
            seed=42,
            enable_negative_aware=True,
            enable_wave7_noise_rejection=True,
            enable_interloop=True,
            scratch_dir=tmp_path / "spy",
            ledger_gz=tmp_path / "spy.jsonl.gz",
            done_map={},
            phase="phaseB_hpo",
            usable_vram_gb=84.0,
            n_assets_ref=4213,
        )
    assert len(captured_calls) == 1
    kw = captured_calls[0]
    assert kw["gradient_checkpointing"] is True
    assert kw["interloop_k"] == 3
    assert kw["noise_deadzone_w"] == pytest.approx(0.35)
    assert kw["w_crps"] == pytest.approx(4.5)
    assert kw["w_churn"] == pytest.approx(0.05)
    assert kw["asam_rho"] == pytest.approx(0.04)

    # LIVE perturbation sensitivity against REAL tc.run_super_champion_trial on D3-memmap splits!
    assert mod.tc.run_super_champion_trial is real_trial_fn
    live_splits = mod.tc.build_synthetic_regime_splits(
        "US_2013", n_train=6, n_val=3, n_cal=2, n_eval=2, n_assets=12, seed=42
    )
    for sp_i, sp_n in enumerate(("train", "val", "cal", "eval")):
        shift = (3 - sp_i) * 4
        for sess in live_splits[sp_n]:
            sess["day_int"] = sess["day_int"] - shift
    fp_live = mod.compute_shared_dataset_fingerprint(live_splits, market="US", regime="US_2013")

    def _run_live(tag: str, **ov: Any) -> tuple[float, float, float]:
        base = dict(
            champion_id="F1_interloop",
            regime="US_2013",
            splits=live_splits,
            fingerprint=fp_live,
            bw_profile=bw,
            device_str="cpu",
            hidden_dim=24,
            backbone_layers=2,
            tabm_k=2,
            num_experts=2,
            interloop_k=2,
            base_lr=2e-3,
            weight_decay=1e-2,
            recency_half_life=None,
            noise_deadzone_w=0.15,
            w_crps=2.0,
            w_churn=0.0,
            asam_rho=0.0,
            epochs=2,
            stop_mode="fixed",
            seed=42,
            enable_negative_aware=False,
            enable_wave7_noise_rejection=True,
            enable_interloop=True,
            scratch_dir=tmp_path / f"live_{tag}",
            ledger_gz=tmp_path / "live_perturb.jsonl.gz",
            done_map={},
            phase=f"perturb_{tag}",
            usable_vram_gb=84.0,
            n_assets_ref=12,
        )
        base.update(ov)
        row = mod._eval_candidate_val_only(**base)
        return (
            float(row["val_rank_ic"]),
            float(row["val_crps"]),
            float(row["val_composite"]),
        )

    # Perturb ALL 5 Phase-B Micro-HPO axes from #661 repro and assert ZERO bit-identical no-ops!
    for axis, v_lo, v_hi in (
        ("interloop_k", 1, 3),
        ("noise_deadzone_w", 0.01, 10.0),
        ("w_crps", 0.1, 50.0),
        ("w_churn", 0.0, 5.0),
        ("asam_rho", 0.0, 0.5),
    ):
        m_lo = _run_live(f"{axis}_lo", **{axis: v_lo})
        m_hi = _run_live(f"{axis}_hi", **{axis: v_hi})
        assert m_lo != m_hi, (
            f"#661 P0-1 regression: perturbing {axis} ({v_lo} vs {v_hi}) was a silent no-op! "
            f"lo={m_lo}, hi={m_hi}"
        )


def test_wave8a_master_v8_fail_closed_d3_fusion_sha_binding_and_wave8bd_flags(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json

    import numpy as np

    from mars_titan.data.dataset_enrichment_v2_full import ENRICHED_V2_FULL_NAMES
    from mars_titan.data.multimodal_gap_filler_v8_sota import (
        CHART_V8_NAMES,
        FUNDAMENTAL_V8_NAMES,
        MACRO_V8_REGIME_NAMES,
        NEWS_V8_NAMES,
    )

    mod = _load_autosize()
    bw = mod.build_blackwell_profile("sm_121", precision="fp32_strict")

    # 1) CLI flags for Wave-8A/8B/8D parse cleanly (incl. --no-* negation and aliases)
    ns_on = mod.parse_args(
        [
            "--market",
            "US",
            "--master-v8-dir",
            str(tmp_path / "v8"),
            "--enable-consciousness",
            "--enable-riemannian-gauge",
        ]
    )
    assert ns_on.master_v8_dir == tmp_path / "v8"
    assert ns_on.enable_consciousness is True
    assert ns_on.enable_riemannian_gauge is True
    ns_off = mod.parse_args(
        ["--no-enable-consciousness", "--no-enable-riemannian-gauge"]
    )
    assert ns_off.enable_consciousness is False
    assert ns_off.enable_riemannian_gauge is False

    # 2) Fail-closed _load_and_verify_master_v8_meta (valid, cross-market, missing, >=19723, gates)
    v8_meta_root = tmp_path / "v8_meta_only"
    (v8_meta_root / "US").mkdir(parents=True)
    man_us = v8_meta_root / "US" / "master_v8_manifest_US.json"
    man_us.write_text(
        json.dumps(
            {
                "schema_version": "master_multimodal_v8_sota_v1",
                "market": "US",
                "max_epoch_day": 19720,
                "max_date": "2023-12-29",
                "gates_passed": True,
                "dataset_sha256": "cafebabe" * 8,
            }
        ),
        encoding="utf-8",
    )
    meta_ok = mod._load_and_verify_master_v8_meta(v8_meta_root, market="US")
    assert meta_ok is not None and meta_ok["dataset_sha256"] == "cafebabe" * 8

    # Cross-market FM-8 mismatch (US dir requested as CN) MUST fail closed
    with pytest.raises(ValueError, match="FM-8"):
        mod._load_and_verify_master_v8_meta(v8_meta_root / "US", market="CN")
    with pytest.raises(ValueError, match="FM-8"):
        mod._load_and_verify_master_v8_meta(v8_meta_root, market="CN")
    # Missing directory MUST fail closed
    with pytest.raises(FileNotFoundError):
        mod._load_and_verify_master_v8_meta(tmp_path / "missing_v8", market="US")
    # Missing market key -> FM-8 ValueError
    man_us.write_text(
        json.dumps({"max_epoch_day": 19720, "gates_passed": True}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="FM-8"):
        mod._load_and_verify_master_v8_meta(v8_meta_root, market="US")
    # Missing / bool / >= 19723 max_epoch_day & 2024+ max_date -> HOLD-OUT SEAL VIOLATION
    for bad_payload in (
        {"market": "US", "gates_passed": True},
        {"market": "US", "max_epoch_day": True, "gates_passed": True},
        {"market": "US", "max_epoch_day": 19723, "gates_passed": True},
        {"market": "US", "max_epoch_day": 19720, "max_date": "2024-01-02", "gates_passed": True},
    ):
        man_us.write_text(json.dumps(bad_payload), encoding="utf-8")
        with pytest.raises(RuntimeError, match="HOLD-OUT SEAL VIOLATION"):
            mod._load_and_verify_master_v8_meta(v8_meta_root, market="US")
    # gates_passed != True (False or truthy string) -> RuntimeError
    for bad_gate in (False, "true", 1):
        man_us.write_text(
            json.dumps({"market": "US", "max_epoch_day": 19720, "gates_passed": bad_gate}),
            encoding="utf-8",
        )
        with pytest.raises(RuntimeError, match="failed prefit gates"):
            mod._load_and_verify_master_v8_meta(v8_meta_root, market="US")

    # 3) Full D3 + Master v8 memmap fusion + load_master_multimodal_v8_bundle verification +
    #    SHA-256 binding + auto-disable under innovations_off!
    rng = np.random.default_rng(77)
    t_len, n_ass = 80, 10
    f_d3 = len(ENRICHED_V2_FULL_NAMES)
    epochs = np.arange(18000, 18000 + t_len * 2, 2, dtype=np.int32)
    dates_arr = np.asarray([f"2020-01-{(i % 28) + 1:02d}" for i in range(t_len)], dtype="U10")
    tickers = [f"US_{i:04d}" for i in range(n_ass)]

    d3_dir = tmp_path / "d3_v8_test"
    d3_dir.mkdir(parents=True)
    np.save(
        d3_dir / "enriched_v2_full_US_fp32.npy",
        rng.normal(0.0, 0.02, size=(t_len, n_ass, f_d3)).astype(np.float32),
    )
    np.savez(
        d3_dir / "universe_index_US.npz",
        session_epochs=epochs,
        session_dates=dates_arr,
        tickers=np.asarray(tickers, dtype="U32"),
        market=np.asarray("US", dtype="U4"),
    )
    d3_man = d3_dir / "manifest.json"
    d3_man.write_text(
        json.dumps(
            {
                "market": "US",
                "n_sessions": t_len,
                "n_assets": n_ass,
                "n_features": f_d3,
                "feature_names": list(ENRICHED_V2_FULL_NAMES),
                "memmap_file": "enriched_v2_full_US_fp32.npy",
                "universe_index_file": "universe_index_US.npz",
                "noise_purity_enabled": False,
                "max_epoch_day": int(epochs[-1]),
                "dataset_sha256": "aa" * 32,
                "gates_passed": True,
            }
        ),
        encoding="utf-8",
    )

    v8_dir = tmp_path / "master_v8_full" / "US"
    v8_dir.mkdir(parents=True)
    np.save(v8_dir / "charts_v8_features.npy", np.full((t_len, n_ass, 16), 0.25, dtype=np.float32))
    np.save(
        v8_dir / "fundamentals_v8_features.npy",
        np.full((t_len, n_ass, 12), -0.50, dtype=np.float32),
    )
    np.save(v8_dir / "news_v8_features.npy", np.full((t_len, n_ass, 8), 0.75, dtype=np.float32))
    np.save(v8_dir / "macro_v8_regime_features.npy", np.full((t_len, 44), 1.25, dtype=np.float32))
    np.save(
        v8_dir / "modality_observed_masks_v8.npy",
        np.ones((t_len, n_ass, 5), dtype=np.uint8),
    )
    np.save(
        v8_dir / "fundamental_staleness_days_v8.npy",
        np.full((t_len, n_ass), 10.0, dtype=np.float32),
    )
    np.savez(
        v8_dir / "universe_index_US.npz",
        session_epochs=epochs,
        session_dates=dates_arr,
        tickers=np.asarray(tickers, dtype="U32"),
    )
    v8_man_payload = {
        "schema_version": "master_multimodal_v8_sota_v1",
        "market": "US",
        "max_epoch_day": int(epochs[-1]),
        "max_date": "2023-12-29",
        "gates_passed": True,
        "dataset_sha256": "bb" * 32,
        "total_v8_features": 80,
        "chart_feature_names": list(CHART_V8_NAMES),
        "fundamental_feature_names": list(FUNDAMENTAL_V8_NAMES),
        "news_feature_names": list(NEWS_V8_NAMES),
        "macro_regime_feature_names": list(MACRO_V8_REGIME_NAMES),
        "files": {
            "charts_v8": "charts_v8_features.npy",
            "fundamentals_v8": "fundamentals_v8_features.npy",
            "news_v8": "news_v8_features.npy",
            "macro_v8_regime": "macro_v8_regime_features.npy",
            "modality_observed_masks": "modality_observed_masks_v8.npy",
            "fundamental_staleness_days": "fundamental_staleness_days_v8.npy",
            "universe_index": "universe_index_US.npz",
        },
    }
    (v8_dir / "master_v8_manifest_US.json").write_text(
        json.dumps(v8_man_payload), encoding="utf-8"
    )

    # Full bundle check via _load_and_verify_master_v8_meta -> load_master_multimodal_v8_bundle
    v8_verified = mod._load_and_verify_master_v8_meta(tmp_path / "master_v8_full", market="US")
    assert v8_verified is not None and v8_verified["dataset_sha256"] == "bb" * 32

    sp_base, _, _ = mod.load_full_history_splits_from_d3_manifest(
        d3_man,
        market="US",
        expect_noise_purity=False,
        master_v8_dir=None,
        label_horizon=5,
        purge_days=5,
        embargo_days=5,
    )
    sp_v8, _, _ = mod.load_full_history_splits_from_d3_manifest(
        d3_man,
        market="US",
        expect_noise_purity=False,
        master_v8_dir=tmp_path / "master_v8_full",
        label_horizon=5,
        purge_days=5,
        embargo_days=5,
    )
    sp_v8_off, _, _ = mod.load_full_history_splits_from_d3_manifest(
        d3_man,
        market="US",
        expect_noise_purity=False,
        master_v8_dir=tmp_path / "master_v8_full",
        innovations_off=True,
        label_horizon=5,
        purge_days=5,
        embargo_days=5,
    )
    assert sp_base["dims"]["physics_dim"] == f_d3
    assert sp_v8["dims"]["physics_dim"] == f_d3 + 80
    assert sp_v8["master_v8_sha256"] == "bb" * 32
    assert sp_v8["master_v8_dims"] == (16, 12, 8, 44)
    # innovations_off cleanly auto-disables Master v8 even when master_v8_dir is passed!
    assert sp_v8_off["dims"]["physics_dim"] == f_d3
    assert sp_v8_off["master_v8_sha256"] is None
    assert sp_v8_off["master_v8_meta"] is None

    # Verify actual fused FP32 values and slice preservation in LazyMemmapSessionSequence
    s0_v8 = sp_v8["train"][0]
    s0_sliced = sp_v8["train"][:2][0]
    assert torch.allclose(s0_v8["physics_v4"][:, f_d3 : f_d3 + 16], torch.full((n_ass, 16), 0.25))
    assert torch.allclose(
        s0_v8["physics_v4"][:, f_d3 + 16 : f_d3 + 28], torch.full((n_ass, 12), -0.50)
    )
    assert torch.allclose(
        s0_v8["physics_v4"][:, f_d3 + 28 : f_d3 + 36], torch.full((n_ass, 8), 0.75)
    )
    assert torch.allclose(s0_v8["physics_v4"][:, -44:], torch.full((n_ass, 44), 1.25))
    assert torch.equal(s0_v8["physics_v4"], s0_sliced["physics_v4"])
    assert bool(s0_v8["modality_mask"].all()) is True

    # Shared dataset_sha256 deterministically binds master_v8_sha256 & writes to locked manifest
    fp_no_v8 = mod.compute_shared_dataset_fingerprint(
        sp_base,
        market="US",
        regime="US_FULL_HISTORY",
        label_horizon=5,
        purge_days=5,
        embargo_days=5,
    )
    fp_with_v8 = mod.compute_shared_dataset_fingerprint(
        sp_v8,
        market="US",
        regime="US_FULL_HISTORY",
        master_v8_sha256=sp_v8["master_v8_sha256"],
        label_horizon=5,
        purge_days=5,
        embargo_days=5,
    )
    assert fp_with_v8.dataset_sha256 != fp_no_v8.dataset_sha256
    assert fp_with_v8.master_v8_sha256 == "bb" * 32
    locked = mod.build_locked_manifest(
        fingerprint=fp_with_v8,
        hardware_target="sm_120",
        precision="fp32_strict",
        champion_results={},
        master_v8_meta=sp_v8["master_v8_meta"],
    )
    assert locked["master_v8_enabled"] is True
    assert locked["master_v8_sha256"] == "bb" * 32
    assert locked["master_v8_schema_version"] == "master_multimodal_v8_sota_v1"

    # Partial/corrupt memmap bundle MUST fail closed
    (v8_dir / "news_v8_features.npy").unlink()
    with pytest.raises(FileNotFoundError, match="incomplete"):
        mod._load_and_verify_master_v8_meta(tmp_path / "master_v8_full", market="US")

    # 4) Verify enable_conscious & enable_gauge forwarding to tc.run_super_champion_trial
    captured: list[dict[str, Any]] = []

    def _spy(*_a: Any, **kw: Any) -> dict[str, Any]:
        captured.append(dict(kw))
        return {"val_rank_ic": 0.06, "val_icir": 0.5, "val_crps": 0.01, "val_nan_count": 0}

    light_sp = _make_light_splits(market="US", n_train=10, n_val=4, n_cal=4, n_eval=4, gap_days=4)
    fp_l = mod.compute_shared_dataset_fingerprint(light_sp, market="US", regime="US_2013")
    with monkeypatch.context() as mp:
        mp.setattr(mod.tc, "run_super_champion_trial", _spy)
        for cid_t, exp_con, exp_gau in (
            ("F1_super_champ", False, False),
            ("F5_apex_conscious", True, False),
            ("F5_apex_gauge", False, True),
        ):
            mod._eval_candidate_val_only(
                champion_id=cid_t,
                regime="US_2013",
                splits=light_sp,
                fingerprint=fp_l,
                bw_profile=bw,
                device_str="cpu",
                hidden_dim=256,
                backbone_layers=2,
                tabm_k=8,
                num_experts=8,
                base_lr=1e-3,
                weight_decay=1e-2,
                recency_half_life=None,
                epochs=1,
                stop_mode="fixed",
                seed=42,
                enable_negative_aware=True,
                enable_consciousness=True,
                enable_riemannian_gauge=True,
                scratch_dir=tmp_path / f"spy_{cid_t}",
                ledger_gz=tmp_path / "spy_w8.jsonl.gz",
                done_map={},
                phase="test_w8",
                usable_vram_gb=84.0,
                n_assets_ref=16,
            )
            assert captured[-1]["enable_conscious"] is exp_con
            assert captured[-1]["enable_gauge"] is exp_gau


def test_wave9g_v9_preload_phys_dim_and_sm121_unified_memory_guard() -> None:
    """Wave-9G regressions: Master v9 215d/224d preload/ZeroCopy + sm_121 <= 54 GB unified guard."""
    mod = _load_autosize()

    assert mod.FULL_HISTORY_PRELOAD_GB == {"US": 19.5, "CN": 4.5}
    assert mod.FULL_HISTORY_PRELOAD_GB_BY_VERSION["v8"] == {"US": 16.0, "CN": 3.8}
    assert mod.FULL_HISTORY_PRELOAD_GB_BY_VERSION["v9"] == {"US": 19.5, "CN": 4.5}
    assert mod.ZERO_COPY_STREAMING_VRAM_GB == pytest.approx(0.02, abs=1e-6)
    assert mod.DEFAULT_PYTORCH_CUDA_ALLOC_CONF == (
        "expandable_segments:True,garbage_collection_threshold:0.6"
    )

    # Master v9 (215d US / 224d CN) vs v8 (169d): eager preload + phys_dim explicitly tracked
    vg_us_v9 = mod.compute_autosize_vram_guard(
        hidden_dim=256,
        backbone_layers=4,
        tabm_k=16,
        num_experts=8,
        n_assets=4213,
        market="US",
        usable_vram_gb=84.0,
        hardware_target="sm_120",
        dataset_version="v9",
    )
    vg_us_v8 = mod.compute_autosize_vram_guard(
        hidden_dim=256,
        backbone_layers=4,
        tabm_k=16,
        num_experts=8,
        n_assets=4213,
        market="US",
        usable_vram_gb=84.0,
        hardware_target="sm_120",
        dataset_version="v8",
    )
    assert vg_us_v9["phys_dim"] == 215 and vg_us_v8["phys_dim"] == 169
    assert vg_us_v9["eager_preload_vram_gb"] == pytest.approx(19.5, abs=0.01)
    assert vg_us_v8["eager_preload_vram_gb"] == pytest.approx(16.0, abs=0.01)
    assert vg_us_v9["est_total_vram_gb"] > vg_us_v8["est_total_vram_gb"]

    # ZeroCopySessionStore at D>=768 budgets 0.02 GB (8.3 MiB US / 1.7 MiB CN)
    vg_us_zc = mod.compute_autosize_vram_guard(
        hidden_dim=1024,
        backbone_layers=4,
        tabm_k=16,
        num_experts=8,
        n_assets=4213,
        market="US",
        usable_vram_gb=84.0,
        hardware_target="sm_120",
        dataset_version="v9",
    )
    assert vg_us_zc["session_streaming_backend"] == "ZeroCopySessionStore"
    assert vg_us_zc["preload_vram_gb"] == pytest.approx(0.02, abs=1e-6)
    assert vg_us_zc["est_total_vram_gb"] == pytest.approx(
        vg_us_zc["est_peak_vram_gb"] + 0.02, abs=0.02
    )

    # DGX GB10 (sm_121) unified-memory guard: <= 54.0 GB cap, preload=False, US D>=256 ckpt=True
    for mkt, n_ass in (("US", 4213), ("CN", 810)):
        for d_val in (256, 384, 512, 768, 1024, 1536, 2048):
            gb = mod.compute_autosize_vram_guard(
                hidden_dim=d_val,
                backbone_layers=4,
                tabm_k=16,
                num_experts=8,
                n_assets=n_ass,
                market=mkt,
                usable_vram_gb=96.0,  # even if caller passes legacy 96 GB, clamped to <= 54.0!
                hardware_target="sm_121",
                dataset_version="v9",
            )
            assert gb["usable_vram_cap_gb"] <= 54.0
            assert gb["gpu_preload_sessions"] is False
            assert gb["session_streaming_backend"] == "ZeroCopySessionStore"
            assert gb["preload_vram_gb"] == pytest.approx(0.02, abs=1e-6)
            assert gb["est_total_vram_gb"] <= 54.0
            assert gb["fits_vram_guard"] is True
            if mkt == "US" and d_val >= 256:
                assert gb["gradient_checkpointing"] is True


def test_wave11_unbiased_full_dataset_scaling_calibrator_v10_continuo_and_gates(
    tmp_path: Path,
) -> None:
    """Wave-11: Unbiased D=256..2048+ calibrator, muP/CompleteP, N_eff, v10/v10_continuo gates."""
    import json

    mod = _load_autosize()

    # 1) Exact muP (`lr / (D/128)`) + CompleteP (`1/sqrt(L/2)`) transfer math across D=256..2048
    base_lr = 1.2e-3
    for d_val in (256, 384, 512, 768, 1024, 1536, 2048):
        for l_val in (2, 3, 4):
            tr = mod.compute_mup_completep_transfer(
                base_lr=base_lr, hidden_dim=d_val, backbone_layers=l_val
            )
            exp_mup = base_lr / (float(d_val) / 128.0)
            assert tr["mup_hidden_lr"] == pytest.approx(exp_mup, rel=1e-5)
            assert tr["input_and_router_lr"] == pytest.approx(base_lr, rel=1e-6)
            assert tr["completep_residual_scale"] == pytest.approx(
                (float(l_val) / 2.0) ** -0.5, rel=1e-5
            )
            if l_val > 2:
                assert tr["completep_hidden_lr"] < tr["mup_hidden_lr"]

    # 2) Full 24y (6,037d US / 4,372d CN) & 98y (1926-2023 US / 34y CN) effective sample size
    #    and FAIL-CLOSED refusal of naive short-window extrapolation bias!
    for mkt in ("US", "CN"):
        ne_v8 = mod.compute_effective_sample_size(market=mkt, dataset_version="v8")
        ne_v9 = mod.compute_effective_sample_size(market=mkt, dataset_version="v9")
        ne_v10 = mod.compute_effective_sample_size(market=mkt, dataset_version="v10")
        ne_cont = mod.compute_effective_sample_size(market=mkt, dataset_version="v10_continuo")
        assert (
            ne_cont["n_eff_total"]
            > ne_v10["n_eff_total"]
            > ne_v9["n_eff_total"]
            > ne_v8["n_eff_total"]
        )
        assert ne_v10["short_to_full_n_eff_ratio"] > 5.0
        assert ne_cont["short_to_full_n_eff_ratio"] > ne_v10["short_to_full_n_eff_ratio"]
        exp_pre = mod.FULL_HISTORY_BENCHMARK_SESSIONS["century_pre"][mkt]
        assert ne_cont["century_pre_sessions"] == exp_pre
        with pytest.raises(ValueError, match="SHORT-WINDOW EXTRAPOLATION BIAS REFUSED"):
            mod.compute_effective_sample_size(
                market=mkt,
                dataset_version="v10",
                modern_sessions=756,
                refuse_short_window_bias=True,
            )

    # 3) UnbiasedFullDatasetScalingCalibrator across D=256..2048+ (incl. 2560) on sm_120 & sm_121
    widths_ext = (256, 384, 512, 768, 1024, 1536, 2048, 2560)
    cal_us_v8 = mod.calibrate_unbiased_full_dataset_scaling(
        market="US", dataset_version="v8", widths=widths_ext, base_lr=base_lr
    )
    cal_us_v9 = mod.calibrate_unbiased_full_dataset_scaling(
        market="US", dataset_version="v9", widths=widths_ext, base_lr=base_lr
    )
    cal_us_v10 = mod.calibrate_unbiased_full_dataset_scaling(
        market="US", dataset_version="v10", widths=widths_ext, base_lr=base_lr
    )
    cal_us_cont = mod.calibrate_unbiased_full_dataset_scaling(
        market="US", dataset_version="v10_continuo", widths=widths_ext, base_lr=base_lr
    )
    assert (
        cal_us_cont["intrinsic_erank_ceiling"]
        > cal_us_v10["intrinsic_erank_ceiling"]
        > cal_us_v9["intrinsic_erank_ceiling"]
        > cal_us_v8["intrinsic_erank_ceiling"]
    )
    assert cal_us_cont["recommended_width"] >= cal_us_v10["recommended_width"]
    assert cal_us_cont["recommended_mup_lr"] == pytest.approx(
        base_lr / (float(cal_us_cont["recommended_width"]) / 128.0), rel=1e-5
    )
    assert cal_us_cont["max_feasible_width_tested"] >= 2048

    # Monotonic eRank saturation with D at fixed L=3, and VRAM <= 84 GB on sm_120
    l3_rows = [r for r in cal_us_cont["grid_table"] if r["backbone_layers"] == 3]
    l3_eranks = [r["predicted_erank"] for r in l3_rows]
    assert l3_eranks == sorted(l3_eranks) and l3_eranks[-1] > l3_eranks[0]
    row_2048 = next(r for r in l3_rows if r["hidden_dim"] == 2048)
    assert row_2048["fits_vram_guard"] is True
    assert row_2048["est_total_vram_gb"] <= 84.0
    assert row_2048["gradient_checkpointing"] is True
    assert row_2048["session_streaming_backend"] == "ZeroCopySessionStore"

    # DGX GB10 (sm_121) strictly capped <= 54.0 GB & W=1 on v10_continuo
    cal_gb10 = mod.calibrate_unbiased_full_dataset_scaling(
        market="US",
        dataset_version="v10_continuo",
        hardware_target="sm_121",
        widths=(256, 512, 1024, 1536, 2048),
    )
    assert cal_gb10["usable_vram_cap_gb"] <= 54.0
    assert cal_gb10["recommended_mps_workers"] == 1
    assert cal_gb10["recommended_vram_guard"]["est_total_vram_gb"] <= 54.0

    # 4) Adaptive learning + strict FP32 + gross_floor >= 0.65 + 20 anti-cheat gates contract
    contract = mod.validate_adaptive_learning_and_anticheat_contract(
        stop_mode="adaptive_learning",
        gross_floor=0.65,
        precision="fp32_strict",
        max_epochs_safety=500,
    )
    assert contract["no_fixed_epoch_limit"] is True
    assert contract["anti_cheat_gates_count"] == 20
    assert len(contract["anti_cheat_gate_ids"]) == 20
    with pytest.raises(ValueError, match="adaptive_learning"):
        mod.validate_adaptive_learning_and_anticheat_contract(stop_mode="fixed")
    with pytest.raises(ValueError, match="gross_floor"):
        mod.validate_adaptive_learning_and_anticheat_contract(gross_floor=0.64)
    with pytest.raises(ValueError, match="fp32_strict"):
        mod.validate_adaptive_learning_and_anticheat_contract(precision="bf16")

    # 5) _load_and_verify_master_v8_meta fail-closed v10 / v10_continuo + matriz_entrenamiento
    v10_root = tmp_path / "v10_continuo_meta" / "US" / "matriz_entrenamiento"
    v10_root.mkdir(parents=True)
    (v10_root / "master_v8_manifest_US.json").write_text(
        json.dumps(
            {
                "schema_version": "master_multimodal_v10_sota_v1",
                "market": "US",
                "max_epoch_day": 19720,
                "max_date": "2023-12-29",
                "gates_passed": True,
                "dataset_sha256": "d4" * 32,
                "dataset_era_mode": "continuo_1926_2023",
                "continuous_century_extension": {"prepended_sessions": 19611},
            }
        ),
        encoding="utf-8",
    )
    meta_ok = mod._load_and_verify_master_v8_meta(
        tmp_path / "v10_continuo_meta",
        market="US",
        expected_dataset_version="v10_continuo",
    )
    assert meta_ok is not None and meta_ok["schema_version"] == "master_multimodal_v10_sota_v1"
    with pytest.raises(ValueError, match="era mismatch"):
        mod._load_and_verify_master_v8_meta(
            tmp_path / "v10_continuo_meta", market="US", expected_dataset_version="v10"
        )
    with pytest.raises(ValueError, match="schema_version mismatch"):
        mod._load_and_verify_master_v8_meta(
            tmp_path / "v10_continuo_meta", market="US", expected_dataset_version="v9"
        )

    # 6) CLI --calibrate-scaling-only end-to-end on CPU
    out_cal_dir = tmp_path / "cal_out"
    rc = mod.main(
        [
            "--calibrate-scaling-only",
            "--market",
            "US",
            "--master-dataset-version",
            "v10_continuo",
            "--hardware-target",
            "sm_120",
            "--champions",
            "F1_super_champ,F5_apex_ultimate_sota",
            "--gross-floor",
            "0.65",
            "--stop-mode",
            "adaptive_learning",
            "--max-epochs-safety",
            "500",
            "--output-dir",
            str(out_cal_dir),
        ]
    )
    assert rc == 0
    out_cal = out_cal_dir / "unbiased_scaling_calibration_US_v10_continuo.json"
    payload = json.loads(out_cal.read_text(encoding="utf-8"))
    assert payload["master_dataset_version"] == "v10_continuo"
    assert payload["schema_version"] == "master_multimodal_v10_sota_v1"
    assert set(payload["champions"].keys()) == {"F1_super_champ", "F5_apex_ultimate_sota"}
    for cid, crep in payload["champions"].items():
        assert crep["recommended_width"] in mod.UNBIASED_SCALING_WIDTH_GRID, cid
        assert crep["convergence_and_anticheat_contract"]["stop_mode"] == "adaptive_learning"
        assert crep["convergence_and_anticheat_contract"]["anti_cheat_gates_count"] == 20

    # 7) CLI --enable-completedp / 10tf / obsessive / CRYPTO + 37/37 registry parity
    ns_cdp = mod.parse_args(
        [
            "--market",
            "CRYPTO",
            "--enable-completedp",
            "--completedp-depth-alpha",
            "1.0",
            "--enable-apex-synthesis",
        ]
    )
    assert ns_cdp.market == "CRYPTO"
    assert ns_cdp.enable_completedp is True
    assert ns_cdp.enable_apex_synthesis is True
    assert ns_cdp.enable_10tf_fusion is False
    assert ns_cdp.enable_obsessive_quant_toolkit is False
    assert ns_cdp.completedp_depth_alpha == pytest.approx(1.0)
    ns_opt = mod.parse_args(
        [
            "--no-enable-completedp",
            "--no-enable-apex-synthesis",
            "--enable-10tf-fusion",
            "--enable-obsessive-quant-toolkit",
        ]
    )
    assert ns_opt.enable_completedp is False
    assert ns_opt.enable_apex_synthesis is False
    assert ns_opt.enable_10tf_fusion is True
    assert ns_opt.enable_obsessive_quant_toolkit is True
    assert len(mod.resolve_champion_list("ALL_37")) == 37
    assert len(mod.resolve_champion_list("ALL_36")) == 37
    assert "F2_holonic_apex" in mod.ALL_AUTOSIZE_CHAMPION_IDS
    assert "F5_apex_synthesis" in mod.ALL_AUTOSIZE_CHAMPION_IDS
    assert "3MEM_M8_apex_synthesis" in mod.ALL_AUTOSIZE_CHAMPION_IDS
    assert "MARS_TITAN_OMNI_5FAM_APEX" in mod.ALL_AUTOSIZE_CHAMPION_IDS
    cal_crypto = mod.calibrate_unbiased_full_dataset_scaling(
        market="CRYPTO",
        dataset_version="v10",
        champion_id="MARS_TITAN_OMNI_5FAM_APEX",
    )
    assert cal_crypto["market"] == "CRYPTO"
    assert cal_crypto["champion_id"] == "MARS_TITAN_OMNI_5FAM_APEX"
    assert cal_crypto["recommended_vram_guard"]["est_total_vram_gb"] <= 84.0




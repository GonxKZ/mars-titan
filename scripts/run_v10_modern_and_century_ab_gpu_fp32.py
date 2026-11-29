#!/usr/bin/env python3
"""Master v10 Moderno (2000-2023) vs Continuo (1926-2023 SIN CORTE EN 2000) All-5-Family GPU Runner.

Runs strictly paired, anti-livelock per-subprocess strict-FP32 GPU benchmarks comparing:
  - Arm `v10`: Dataset 1 (`dataset_v10_moderno_2000_2023`, strictly 2000-2023 US / 2006-2023 CN)
  - Arm `v10_continuo`: Dataset 2 (`dataset_v10_continuo_1926_2023`, UNBROKEN 1926-2023 US /
    1990-2023 CN — SIN CORTE NI RESET EN 2000, continuous episodic memory flow across 1999->2000!)

across ALL 5 official MARS-TITAN model families (`F1`, `F2`, `F3`, `F4+W7A`, `F5`, `F5+W7A`,
`3MEM_M8`, plus `D=256` `F5_apex_ultimate_sota`) on BOTH `CN` and `US` markets on the EXACT
same sealed `2023` OOS window (`< 2024-01-01`), strict IEEE `FP32`, `gross >= 0.65`, `0` NaN/Inf.
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime
import hashlib
import json
import os
import subprocess
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
REPO_SRC = REPO_ROOT / "src"
SCRIPTS_DIR = Path(__file__).resolve().parent


def _ensure_paths() -> None:
    for p in (str(REPO_SRC), str(SCRIPTS_DIR)):
        if p not in sys.path:
            sys.path.insert(0, p)


@dataclass(frozen=True)
class V10TrialSpec:
    """Declarative specification for one Master v10 Modern or Continuous-1926 trial."""

    suite: str
    pair_id: str
    arm_label: str
    dataset_arm: str  # "v10" or "v10_continuo"
    market: str  # "CN" or "US"
    regime: str  # "CN_2013" or "US_2013"
    champion_id: str
    hidden_dim: int
    tabm_k: int
    stop_mode: str  # "fixed" or "adaptive_learning"
    epochs: int
    seed: int
    n_train_sessions: int = 360
    use_external_40: bool = False
    enable_jepa_pretrain: bool = False
    enable_negative_aware: bool = False
    enable_wave7_noise_rejection: bool = False
    recency_half_life: int = 0
    n_trials_dsr: int = 14
    gradient_checkpointing: bool = False
    max_pre2000_sessions: int = 0


def build_v10_all5fam_specs(
    markets: Sequence[str] = ("CN", "US"),
    arms: Sequence[str] = ("v10", "v10_continuo"),
    *,
    include_d256_champions: bool = True,
    max_pre2000_sessions: int = 1200,
    continuo_recency_half_life: int = -1,
) -> list[V10TrialSpec]:
    """Build exact All-5-Family + 3MEM_M8 benchmark specs matching Wave-10 parity."""
    mkt_list = [m.strip().upper() for m in markets if m.strip()]
    arm_list = [a.strip().lower() for a in arms if a.strip()]
    specs: list[V10TrialSpec] = []

    d128_families: tuple[tuple[str, str, bool], ...] = (
        ("F1_super_champ", "F1", False),
        ("F2_super_champ", "F2", False),
        ("F3_super_champ", "F3", False),
        ("F4_super_champ", "F4_W7A", True),
        ("F5_super_champ", "F5", False),
        ("F5_apex_noise_disentangled", "F5_W7A", True),
        ("3MEM_M8_super_crown", "3MEM_M8", False),
    )

    for mkt in mkt_list:
        regime = "CN_2013" if mkt == "CN" else "US_2013"
        rhl_256 = 756 if mkt == "CN" else 1260
        cont_rhl = (
            rhl_256 if int(continuo_recency_half_life) < 0 else int(continuo_recency_half_life)
        )
        for cid, tag, use_w7 in d128_families:
            pid = f"{mkt}2023_D128_{tag}_s42"
            for arm in arm_list:
                is_cont = arm == "v10_continuo"
                specs.append(
                    V10TrialSpec(
                        suite=f"v10_all5fam_{mkt.lower()}2023_d128",
                        pair_id=pid,
                        arm_label=f"{pid}__{arm}",
                        dataset_arm=arm,
                        market=mkt,
                        regime=regime,
                        champion_id=cid,
                        hidden_dim=128,
                        tabm_k=8,
                        stop_mode="fixed",
                        epochs=3,
                        seed=42,
                        n_train_sessions=360,
                        use_external_40=False,
                        enable_jepa_pretrain=False,
                        enable_negative_aware=False,
                        enable_wave7_noise_rejection=use_w7,
                        recency_half_life=cont_rhl,
                        n_trials_dsr=14,
                        gradient_checkpointing=False,
                        max_pre2000_sessions=int(max_pre2000_sessions) if is_cont else 0,
                    )
                )

        if include_d256_champions:
            pid_256 = f"{mkt}2023_D256_F5_ultimate_s42"
            for arm in arm_list:
                is_cont = arm == "v10_continuo"
                specs.append(
                    V10TrialSpec(
                        suite=f"v10_champ_{mkt.lower()}2023_d256",
                        pair_id=pid_256,
                        arm_label=f"{pid_256}__{arm}",
                        dataset_arm=arm,
                        market=mkt,
                        regime=regime,
                        champion_id="F5_apex_ultimate_sota",
                        hidden_dim=256,
                        tabm_k=16,
                        stop_mode="adaptive_learning",
                        epochs=500,
                        seed=42,
                        n_train_sessions=1200,
                        use_external_40=True,
                        enable_jepa_pretrain=True,
                        enable_negative_aware=True,
                        enable_wave7_noise_rejection=True,
                        recency_half_life=rhl_256,
                        n_trials_dsr=34,
                        gradient_checkpointing=(mkt == "US"),
                        max_pre2000_sessions=int(max_pre2000_sessions) if is_cont else 0,
                    )
                )
    return specs


def v10_record_id(spec: V10TrialSpec) -> str:
    payload = dataclasses.asdict(spec)
    h = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()[:10]
    return (
        f"w10v10__{spec.pair_id}__{spec.dataset_arm}"
        f"__D{spec.hidden_dim}_K{spec.tabm_k}_s{spec.seed}_{h}"
    )


def run_single_v10_trial(
    spec: V10TrialSpec,
    *,
    device_str: str,
    hardware_target: str,
    multiyear_panel_dir: Path,
    full_d3_dir: Path,
    external_multimodal_dir: Path | None,
    dataset_modern_dir: Path,
    dataset_continuous_dir: Path | None,
    out_gz: Path,
    npz_dir: Path,
    min_mem_avail_gb: float,
    gross_floor: float,
) -> dict[str, Any]:
    """Execute ONE strict-FP32 Master v10 (Modern 2000+ or Continuous 1926+) trial."""
    os.environ.setdefault(
        "PYTORCH_CUDA_ALLOC_CONF",
        "expandable_segments:True,garbage_collection_threshold:0.6",
    )
    if spec.dataset_arm == "v10_continuo" and int(spec.max_pre2000_sessions) > 0:
        os.environ["MARS_TITAN_MAX_PRE2000_SESSIONS"] = str(int(spec.max_pre2000_sessions))
    import torch

    torch.set_num_threads(2)
    if device_str.startswith("cuda") and torch.cuda.is_available():
        dev_idx = torch.device(device_str).index
        torch.cuda.set_per_process_memory_fraction(0.40, 0 if dev_idx is None else dev_idx)

    _ensure_paths()
    import run_wave7_noise_and_variants_gpu_fp32 as w7
    import run_wave9_ab_gpu_fp32 as w9
    import train_and_certify_5families_fp32 as s6

    from mars_titan.ops.blackwell_fp32_profile import build_blackwell_profile

    rid = v10_record_id(spec)
    done_map = w9.load_done_gz(out_gz)
    if rid in done_map:
        print(f"[V10-SINGLE][SKIP-DONE] {rid}", flush=True)
        return done_map[rid]

    mem_before = w9.assert_ram_headroom(min_mem_avail_gb, context=f"v10_trial {spec.arm_label}")
    bw_profile = build_blackwell_profile(
        "cpu" if device_str == "cpu" else hardware_target,
        precision="fp32_strict",
    )

    mkt = spec.market.upper()
    panel_pt = multiyear_panel_dir / f"multiyear_panel_{mkt}_a0_s2100.pt"
    d3_mkt_dir = full_d3_dir / mkt
    splits = w7.build_full_history_splits_from_panel(
        market=mkt,
        panel_pt=panel_pt,
        full_d3_mkt_dir=d3_mkt_dir,
        include_noise_purity=True,
        n_train_sessions=int(spec.n_train_sessions),
    )

    sha_parts = [str(splits.get("dataset_sha256", ""))]
    if spec.use_external_40:
        if external_multimodal_dir is None:
            raise ValueError("--external-multimodal-dir required when use_external_40=True")
        splits = s6.attach_external_multimodal_to_splits(
            splits, external_multimodal_dir, market=mkt
        )
        sha_parts.append(str(splits["external_multimodal_sha256"]))
        splits["enrichment_mode"] = f"{splits['enrichment_mode']}+EXT40"

    if spec.dataset_arm == "v10_continuo":
        if dataset_continuous_dir is None or not Path(dataset_continuous_dir).exists():
            raise ValueError(
                "M11 fail-closed: dataset_arm='v10_continuo' requires a valid "
                "--dataset-continuous-dir (silent fallback to modern v10 is forbidden)."
            )
        target_dir = dataset_continuous_dir
    else:
        target_dir = dataset_modern_dir
    # attach_master_v8_to_splits automatically detects `continuous_century_extension` when pointing
    # at dataset_v10_continuo_1926_2023 and prepends unbroken 1926-1999 sessions with ZERO cut!
    splits = s6.attach_master_v8_to_splits(splits, target_dir, market=mkt)
    sha_parts.append(str(splits["master_v8_sha256"]))
    arm_tag = "MASTER_V10_CONTINUO_1926" if spec.dataset_arm == "v10_continuo" else "MASTER_V10"
    splits["enrichment_mode"] = f"{splits['enrichment_mode']}+{arm_tag}"
    splits["dataset_sha256"] = hashlib.sha256("|".join(sha_parts).encode("utf-8")).hexdigest()

    d9_dims = list(splits["daily_v9_dims"]) if splits.get("daily_v9_dims") else [0, 0]
    pre_n = int(splits.get("continuous_century_prepended", 0))
    print(
        f"[V10-TRIAL][START][{spec.suite}][{spec.arm_label}] "
        f"market={mkt} cid={spec.champion_id} D={spec.hidden_dim} K={spec.tabm_k} "
        f"train_total={len(splits['train'])} (pre2000_cont={pre_n}) "
        f"phys_dim={splits['dims']['physics_dim']} daily_v10_dims={d9_dims} "
        f"master_schema={splits.get('master_v8_schema_version')} ram_avail={mem_before:.1f}GiB",
        flush=True,
    )

    is_adaptive = spec.stop_mode == "adaptive_learning"
    eff_rhl: int | None = int(spec.recency_half_life) if int(spec.recency_half_life) > 0 else None
    raw_rec = s6.run_super_champion_trial(
        champion_id=spec.champion_id,
        regime=spec.regime,
        splits=splits,
        bw_profile=bw_profile,
        device_str=device_str,
        hidden_dim=int(spec.hidden_dim),
        epochs=int(spec.epochs),
        seed=int(spec.seed),
        n_trials_dsr=int(spec.n_trials_dsr),
        jsonl_path=None,
        npz_dir=npz_dir / mkt,
        tabm_k=int(spec.tabm_k),
        recency_half_life=eff_rhl,
        stop_mode="adaptive_learning" if is_adaptive else "fixed",
        min_epochs=4 if is_adaptive else int(spec.epochs),
        max_epochs=int(spec.epochs),
        patience=4,
        warmdown_epochs=3,
        enable_jepa_pretrain=bool(spec.enable_jepa_pretrain),
        jepa_min_epochs=2,
        jepa_max_epochs=6,
        jepa_patience=2,
        enable_negative_aware=bool(spec.enable_negative_aware),
        enable_wave7_noise_rejection=bool(spec.enable_wave7_noise_rejection),
        gradient_checkpointing=bool(spec.gradient_checkpointing),
        gross_floor=float(gross_floor),
        node_id=f"dgx_gb10_{mkt.lower()}_{spec.dataset_arm}",
        record_id_prefix=f"w10_{spec.dataset_arm}",
    )

    if raw_rec.get("allow_tf32") is not False or raw_rec.get("autocast_enabled") is not False:
        raise RuntimeError("Strict FP32 contract violated!")
    if raw_rec.get("strictly_pre_2024") is not True:
        raise RuntimeError("Pre-2024 seal violated!")

    npz_path = Path(str(raw_rec["npz_path"]))
    audited = w9._audit_npz_full_metrics(
        npz_path,
        market=mkt,
        n_trials_dsr=int(spec.n_trials_dsr),
        gross_floor=float(gross_floor),
    )

    mem_after = round(w9.read_mem_available_gib(), 2)
    rec: dict[str, Any] = dict(
        record_id=rid,
        suite=spec.suite,
        pair_id=spec.pair_id,
        arm_label=spec.arm_label,
        dataset_arm=spec.dataset_arm,
        market=mkt,
        regime=spec.regime,
        source="multiyear_2023",
        champion_id=spec.champion_id,
        precision=str(raw_rec["precision"]),
        allow_tf32=bool(raw_rec["allow_tf32"]),
        autocast_enabled=bool(raw_rec["autocast_enabled"]),
        strictly_pre_2024=bool(raw_rec["strictly_pre_2024"]),
        enrichment_mode=str(splits["enrichment_mode"]),
        hidden_dim=int(spec.hidden_dim),
        tabm_k=int(spec.tabm_k),
        stop_mode=spec.stop_mode,
        epochs=int(spec.epochs),
        epochs_run=int(raw_rec.get("epochs_run", spec.epochs)),
        best_val_epoch=int(raw_rec.get("best_val_epoch", 1)),
        jepa_epochs_run=int(raw_rec.get("pretrain_epochs_run", 0)),
        stop_reason=str(raw_rec.get("stop_reason", "")),
        seed=int(spec.seed),
        physics_dim=int(splits["dims"]["physics_dim"]),
        daily_v9_dims=d9_dims,
        n_train_sessions=len(splits["train"]),
        continuous_century_prepended=pre_n,
        n_val_sessions=len(splits["val"]),
        n_cal_sessions=len(splits["cal"]),
        n_eval_sessions=len(splits["eval"]),
        dataset_sha256=str(splits["dataset_sha256"]),
        external_multimodal_sha256=splits.get("external_multimodal_sha256"),
        master_dataset_sha256=splits.get("master_v8_sha256"),
        master_schema_version=splits.get("master_v8_schema_version"),
        val_rank_ic=w9._safe_round(raw_rec.get("val_rank_ic"), 5),
        peak_vram_mb=w9._safe_round(raw_rec.get("peak_vram_mb"), 1),
        wall_s=w9._safe_round(raw_rec.get("wall_s"), 1),
        mem_available_gib_before=mem_before,
        mem_available_gib_after=mem_after,
        npz_path=str(npz_path),
        generated_utc=datetime.datetime.now(datetime.UTC).isoformat(),
    )
    rec.update(audited)
    w9.append_record_gz(out_gz, rec)
    print(
        f"[V10-TRIAL][DONE][{spec.arm_label}] "
        f"IC={rec['oos_rank_ic']:+.5f} SR1/2={rec['oos_sr_1x']:+.2f}/{rec['oos_sr_2x']:+.2f} "
        f"shSR1/2={rec['shaper_sr1x']:+.2f}/{rec['shaper_sr2x']:+.2f} "
        f"DD1={rec['oos_max_dd_1x']:.4f} TO={rec['oos_turnover']:.3f} "
        f"gross={rec['oos_mean_gross']:.3f} nan={rec['oos_nan_count']} "
        f"wall={rec['wall_s']:.1f}s ram={mem_after:.1f}GiB",
        flush=True,
    )
    return rec


def run_orchestrator(ns: argparse.Namespace) -> None:
    _ensure_paths()
    import run_wave9_ab_gpu_fp32 as w9

    markets = [m.strip().upper() for m in str(ns.markets).split(",") if m.strip()]
    arms = [a.strip().lower() for a in str(ns.arms).split(",") if a.strip()]
    specs = build_v10_all5fam_specs(
        markets=markets,
        arms=arms,
        include_d256_champions=not bool(ns.skip_d256),
        max_pre2000_sessions=int(ns.max_pre2000_sessions),
        continuo_recency_half_life=int(ns.continuo_recency_half_life),
    )
    out_gz = Path(ns.out_gz)

    for spec in specs:
        rid = v10_record_id(spec)
        done_map = w9.load_done_gz(out_gz)
        if rid in done_map:
            print(f"[V10-ORCH][RESUME-SKIP] {spec.arm_label} ({rid})", flush=True)
            continue

        for wait_i in range(60):
            avail = w9.read_mem_available_gib()
            if avail >= float(ns.min_mem_avail_gb):
                break
            if wait_i % 4 == 0:
                print(
                    f"[V10-ORCH][RAM-WAIT] {spec.arm_label} avail={avail:.1f}GiB "
                    f"< {float(ns.min_mem_avail_gb):.1f}GiB (retry {wait_i + 1}/60)",
                    flush=True,
                )
            time.sleep(15.0)
        w9.assert_ram_headroom(float(ns.min_mem_avail_gb), context=f"v10 parent {spec.arm_label}")

        cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--mode",
            "single_trial",
            "--trial-spec-json",
            json.dumps(dataclasses.asdict(spec), sort_keys=True),
            "--device",
            ns.device,
            "--hardware-target",
            ns.hardware_target,
            "--multiyear-panel-dir",
            ns.multiyear_panel_dir,
            "--full-d3-dir",
            ns.full_d3_dir,
            "--dataset-modern-dir",
            ns.dataset_modern_dir,
            "--out-gz",
            ns.out_gz,
            "--npz-dir",
            ns.npz_dir,
            "--min-mem-avail-gb",
            str(ns.min_mem_avail_gb),
            "--gross-floor",
            str(ns.gross_floor),
        ]
        if str(ns.external_multimodal_dir).strip():
            cmd.extend(["--external-multimodal-dir", ns.external_multimodal_dir])
        if str(ns.dataset_continuous_dir).strip():
            cmd.extend(["--dataset-continuous-dir", ns.dataset_continuous_dir])

        env = dict(os.environ)
        env["PYTHONPATH"] = f"{REPO_SRC}:{SCRIPTS_DIR}" + (
            f":{env['PYTHONPATH']}" if env.get("PYTHONPATH") else ""
        )
        env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True,garbage_collection_threshold:0.6"
        t0 = time.perf_counter()
        print(
            f"[V10-ORCH][SPAWN] {spec.arm_label} ram_avail={w9.read_mem_available_gib():.1f}GiB",
            flush=True,
        )
        proc = subprocess.run(cmd, env=env, check=False)
        dt = time.perf_counter() - t0
        if proc.returncode != 0:
            raise RuntimeError(
                f"V10 subprocess failed for {spec.arm_label}: exit={proc.returncode} wall={dt:.1f}s"
            )
        print(
            f"[V10-ORCH][EXIT-0] {spec.arm_label} wall={dt:.1f}s "
            f"ram_avail={w9.read_mem_available_gib():.1f}GiB",
            flush=True,
        )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description=(
            "Master v10 Moderno (2000-2023) & Continuo (1926-2023 sin corte) All-5-Family Runner"
        )
    )
    ap.add_argument("--mode", choices=("orchestrate", "single_trial"), default="orchestrate")
    ap.add_argument("--markets", default="CN,US")
    ap.add_argument("--arms", default="v10,v10_continuo")
    ap.add_argument("--skip-d256", action="store_true")
    ap.add_argument("--max-pre2000-sessions", type=int, default=1200)
    ap.add_argument("--continuo-recency-half-life", type=int, default=-1)
    ap.add_argument("--trial-spec-json", default="")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--hardware-target", default="sm_121")
    ap.add_argument("--multiyear-panel-dir", required=True)
    ap.add_argument("--full-d3-dir", required=True)
    ap.add_argument("--external-multimodal-dir", default="")
    ap.add_argument("--dataset-modern-dir", required=True)
    ap.add_argument("--dataset-continuous-dir", default="")
    ap.add_argument("--out-gz", required=True)
    ap.add_argument("--npz-dir", required=True)
    ap.add_argument("--min-mem-avail-gb", type=float, default=35.0)
    ap.add_argument("--gross-floor", type=float, default=0.65)
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    ns = parse_args(argv)
    if ns.mode == "single_trial":
        spec = V10TrialSpec(**json.loads(ns.trial_spec_json))
        run_single_v10_trial(
            spec,
            device_str=ns.device,
            hardware_target=ns.hardware_target,
            multiyear_panel_dir=Path(ns.multiyear_panel_dir),
            full_d3_dir=Path(ns.full_d3_dir),
            external_multimodal_dir=(
                Path(ns.external_multimodal_dir)
                if str(ns.external_multimodal_dir).strip()
                else None
            ),
            dataset_modern_dir=Path(ns.dataset_modern_dir),
            dataset_continuous_dir=(
                Path(ns.dataset_continuous_dir) if str(ns.dataset_continuous_dir).strip() else None
            ),
            out_gz=Path(ns.out_gz),
            npz_dir=Path(ns.npz_dir),
            min_mem_avail_gb=float(ns.min_mem_avail_gb),
            gross_floor=float(ns.gross_floor),
        )
        return 0
    run_orchestrator(ns)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

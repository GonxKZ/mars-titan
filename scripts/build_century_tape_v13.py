#!/usr/bin/env python3
"""Build the historical tape (US 1926-1999 / CN 1990-2005) for dataset v13.

Modes:
  gemini_d01  the reference builder called unchanged;
  v13         same construction and features with the v13 corrections (each has a switch);
  report      before/after figures by era from the two parquet panels (gemini_d01 vs v13).

Output goes to <out-root>/<mode>/ in the reference format (century_pre2000_sessions_{MKT}.pt,
century_pre2000_panel_{MKT}.parquet, century_panel_manifest_{MKT}.json) plus
century_tape_run_{MKT}.json with wall time, peak memory and the SHA-256 of every output.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time
from pathlib import Path
from typing import Any

from mars_titan.data.century_tape_v13 import (
    DEEP_SPLIT_RATIOS,
    MILD_SPLIT_RATIOS,
    CenturyTapeConfig,
    SplitRule,
    build_century_tape_gemini_d01,
    build_century_tape_v13,
    compare_century_tapes,
    load_bridge_inputs,
    peak_memory_bytes,
    sha256_file,
)

DEFAULT_LAKE = Path("/home/gpic/.local/state/mars-titan/multiframe_market_lake_v10")
DEFAULT_OUT_ROOT = Path("/home/gpic/.local/state/mars-titan/dataset_v13_launch/century")
DEFAULT_PANELS = Path("/home/gpic/.local/state/mars-titan/dataset_v13_launch/panels")
DEFAULT_PREPARED = Path(
    "/home/gonzalo/.local/state/mars-titan/history-2000-20261007/materialization/"
    "prepared-v3.1/prepared"
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--mode", choices=("gemini_d01", "v13", "report"), required=True)
    ap.add_argument("--market", choices=("US", "CN"), required=True)
    ap.add_argument("--lake-v10-dir", default=str(DEFAULT_LAKE))
    ap.add_argument("--out-root", default=str(DEFAULT_OUT_ROOT))
    ap.add_argument("--out-dir", default="", help="exact output folder (overrides out-root/mode)")
    ap.add_argument("--all-off", action="store_true", help="v13 with every correction off")
    ap.add_argument("--no-keep-invalid-as-absent", action="store_true", help="correction 1 off")
    ap.add_argument("--no-split-detection", action="store_true", help="correction 2 off")
    ap.add_argument("--no-quality-flags", action="store_true", help="correction 3 off")
    ap.add_argument("--max-assets-per-session", type=int, default=0, help="correction 4: 0 = none")
    ap.add_argument("--no-bridge", action="store_true", help="correction 5 off")
    ap.add_argument("--split-include-mild", action="store_true", help="also 4:3, 5:4, 6:5, 5:3")
    ap.add_argument("--modern-panel-dir", default="", help="default: <panels>/<market>")
    ap.add_argument("--prepared-root", default=str(DEFAULT_PREPARED))
    ap.add_argument(
        "--baostock-root",
        default="",
        help="optional BaoStock root for survivorship-free CN 1990-1999 equities",
    )
    ap.add_argument("--ref-dir", default="", help="report: reference folder (default gemini_d01)")
    ap.add_argument("--new-dir", default="", help="report: v13 folder (default v13)")
    return ap.parse_args(argv)


def config_from_args(ns: argparse.Namespace) -> CenturyTapeConfig:
    if ns.all_off:
        return CenturyTapeConfig.reference()
    ratios = DEEP_SPLIT_RATIOS + (MILD_SPLIT_RATIOS if ns.split_include_mild else ())
    return CenturyTapeConfig(
        keep_invalid_as_absent=not ns.no_keep_invalid_as_absent,
        detect_splits=(not ns.no_split_detection) and ns.market == "US",
        quality_flags=not ns.no_quality_flags,
        max_assets_per_session=int(ns.max_assets_per_session),
        bridge=not ns.no_bridge,
        split_rule=SplitRule(ratios=ratios),
    )


def main(argv: list[str] | None = None) -> int:
    ns = parse_args(argv)
    if ns.mode == "report":
        ref_dir = Path(ns.ref_dir) if ns.ref_dir else Path(ns.out_root) / "gemini_d01"
        new_dir = Path(ns.new_dir) if ns.new_dir else Path(ns.out_root) / "v13"
        rep = compare_century_tapes(ref_dir, new_dir, ns.market, temp_dir=new_dir / "_duck_tmp")
        dst = new_dir / f"century_tape_report_{ns.market}.json"
        dst.write_text(json.dumps(rep, indent=2, sort_keys=True), encoding="utf-8")
        print(json.dumps(rep, indent=2, sort_keys=True), flush=True)
        return 0
    out_dir = Path(ns.out_dir) if ns.out_dir else Path(ns.out_root) / ns.mode
    out_dir.mkdir(parents=True, exist_ok=True)
    lake = Path(ns.lake_v10_dir)
    t0 = time.time()
    run: dict[str, Any] = {"mode": ns.mode, "market": ns.market, "out_dir": str(out_dir)}
    if ns.mode == "gemini_d01":
        summary = build_century_tape_gemini_d01(lake, out_dir, ns.market)
    else:
        cfg = config_from_args(ns)
        bridge_inputs = None
        if cfg.bridge:
            panel_dir = (
                Path(ns.modern_panel_dir) if ns.modern_panel_dir else DEFAULT_PANELS / ns.market
            )
            bridge_inputs = load_bridge_inputs(panel_dir, Path(ns.prepared_root), ns.market)
            run["bridge_first_modern_valid_date"] = bridge_inputs.first_modern_valid_date
            run["bridge_calendar_sessions"] = len(bridge_inputs.sessions)
        run["config"] = dataclasses.asdict(cfg)
        bs_root = Path(ns.baostock_root) if ns.baostock_root else None
        if bs_root is not None:
            run["baostock_root"] = str(bs_root)
        summary = build_century_tape_v13(
            lake,
            out_dir,
            ns.market,
            cfg,
            bridge_inputs=bridge_inputs,
            baostock_root=bs_root,
        )
    run["wall_seconds"] = round(time.time() - t0, 1)
    run.update(peak_memory_bytes())
    sha = {"pt": sha256_file(Path(summary["pt_path"]))}
    sha["parquet"] = sha256_file(Path(summary["parquet_path"]))
    if summary.get("bridge_pt_path"):
        sha["bridge_pt"] = sha256_file(Path(summary["bridge_pt_path"]))
    run["sha256"] = sha
    run["summary"] = {k: v for k, v in summary.items() if k not in ("stats", "config")}
    (out_dir / f"century_tape_run_{ns.market}.json").write_text(
        json.dumps(run, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(json.dumps(run, indent=2, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

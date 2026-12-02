#!/usr/bin/env python3
"""Train one external rival on the full V13 dataset under the rules of our own models.

Every rival goes through the same steps: all train sessions each epoch, early stopping by
validation rank IC (patience, no fixed number of epochs), atomic checkpoints with resume, JSONL
telemetry, strict FP32, and cal/eval predictions in the canonical archive the audit reads.

    PYTHONPATH=src:scripts python scripts/run_rivals_v13_fp32.py \\
        --rival master_official --market CN --dataset-arm v13_moderno_2000 \\
        --data-root /home/gpic/.local/state/mars-titan/dataset_v13_launch \\
        --out-root /home/gpic/.local/state/mars-titan/rivals_v13/runs --seed 42 --max-hours 6

Launching the same command again resumes a paused run. Exit code 0: finished; 3: paused with its
state saved (launch again to continue); 1: error. The device is the CPU unless --device cuda.
"""

from __future__ import annotations

import argparse
import json
import signal
import sys
import threading
import traceback
from collections.abc import Sequence
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT / "src"), str(REPO_ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

EXIT_DONE = 0
EXIT_ERROR = 1
EXIT_PAUSED = 3
DATASET_ARMS = (
    "v13_moderno_2000",
    "v13_continuo_1926",
    "v14_crypto_24x7",
    "v14_window_2020_2023",
)


def _parse_option(raw: str) -> tuple[str, Any]:
    key, sep, value = raw.partition("=")
    if not sep or not key.strip():
        raise argparse.ArgumentTypeError(f"expected key=value, got {raw!r}")
    try:
        return key.strip(), json.loads(value)
    except json.JSONDecodeError:
        return key.strip(), value


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    from mars_titan.models.rivals_v13.engine import DEFAULT_TOOLS_DIR, DEFAULT_WEIGHTS_DIR
    from mars_titan.models.rivals_v13.registry import RIVAL_NAMES

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--list", action="store_true", help="print the catalogue of rivals and exit")
    p.add_argument(
        "--summary",
        action="store_true",
        help="print one line per run found under --out-root (status, epochs, IC) and exit",
    )
    p.add_argument("--rival", choices=RIVAL_NAMES)
    p.add_argument("--market", choices=("US", "CN", "CRYPTO"))
    p.add_argument("--dataset-arm", choices=DATASET_ARMS)
    p.add_argument("--data-root", help="folder that holds store/<MARKET>/{modern,century}")
    p.add_argument("--out-root", help="folder for runs, checkpoints, telemetry and archives")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-hours", type=float, default=None, help="pause after this many hours")
    p.add_argument("--device", default="cpu", help="cpu (default) or cuda / cuda:0")
    p.add_argument("--tag", default="", help="suffix that keeps runs with other settings apart")
    rule = p.add_argument_group("stopping rule (the same for every rival)")
    rule.add_argument("--min-epochs", type=int, default=6)
    rule.add_argument("--patience", type=int, default=4)
    rule.add_argument("--min-delta", type=float, default=5e-4)
    rule.add_argument("--max-epochs", type=int, default=200, help="safety ceiling")
    model = p.add_argument_group("model and optimisation (default: the values of each rival)")
    model.add_argument("--lookback", type=int, default=8, help="sessions in a causal window")
    model.add_argument("--lr", type=float, default=None)
    model.add_argument("--weight-decay", type=float, default=None)
    model.add_argument("--d-model", type=int, default=None)
    model.add_argument("--dropout", type=float, default=None)
    model.add_argument(
        "--train-order", choices=("block_shuffle", "chrono"), default="block_shuffle"
    )
    model.add_argument("--shuffle-block", type=int, default=64)
    model.add_argument("--scale-calibration", choices=("auto", "none"), default="auto")
    model.add_argument(
        "--blocks",
        default="auto",
        help="feature blocks joined to physics_v4 as for our models: auto (every verified\n"
        "block), none, or a comma-separated list",
    )
    model.add_argument(
        "--option",
        action="append",
        default=[],
        type=_parse_option,
        metavar="KEY=VALUE",
        help="rival-specific setting, e.g. beta=5, kronos_model=small, tabular_max_gb=12",
    )
    ops = p.add_argument_group("operation")
    ops.add_argument("--ckpt-every-min", type=float, default=15.0)
    ops.add_argument("--cache-sessions", type=int, default=96)
    ops.add_argument("--threads", type=int, default=4)
    ops.add_argument("--hardware", default="dgx_gb10", help="GPU profile when --device cuda")
    ops.add_argument("--gpu-mem-fraction", type=float, default=None)
    ops.add_argument("--tools-dir", default=DEFAULT_TOOLS_DIR, help="clones of official code")
    ops.add_argument("--weights-dir", default=DEFAULT_WEIGHTS_DIR, help="official weights")
    args = p.parse_args(argv)
    if args.summary and not args.out_root:
        p.error("--summary needs --out-root")
    if not args.list and not args.summary:
        missing = [
            f"--{name.replace('_', '-')}"
            for name in ("rival", "market", "dataset_arm", "data_root", "out_root")
            if getattr(args, name) in (None, "")
        ]
        if missing:
            p.error("missing: " + ", ".join(missing))
    return args


def catalogue() -> list[dict[str, str]]:
    from mars_titan.models.rivals_v13.registry import SPECS

    return [
        dict(
            rival=spec.name,
            id=spec.rival_id,
            origin=spec.origin,
            inputs=spec.inputs,
            reference=spec.reference,
        )
        for spec in SPECS.values()
    ]


def summarize_runs(out_root: str) -> list[dict[str, Any]]:
    """One row per run folder under the output root, read from its receipt."""
    rows: list[dict[str, Any]] = []
    for path in sorted(Path(out_root).glob("*/*/*/receipt.json")):
        receipt = json.loads(path.read_text(encoding="utf-8"))
        row = {
            key: receipt.get(key)
            for key in (
                "rival",
                "origin",
                "market",
                "dataset_arm",
                "seed",
                "tag",
                "status",
                "stop_reason",
                "n_parameters",
                "epochs",
                "best_epoch",
                "best_val_ic",
                "elapsed_total_s",
            )
        }
        for split in ("val", "cal", "eval"):
            row[f"{split}_ic"] = (receipt.get(split) or {}).get("ic")
        row["blocks"] = (receipt.get("data") or {}).get("blocks")
        row["npz"] = (receipt.get("npz") or {}).get("path")
        rows.append(row)
    return rows


def config_from_args(args: argparse.Namespace) -> Any:
    from mars_titan.models.rivals_v13.engine import RunConfig

    return RunConfig(
        rival=args.rival,
        market=args.market,
        dataset_arm=args.dataset_arm,
        data_root=str(args.data_root),
        out_root=str(args.out_root),
        seed=int(args.seed),
        tag=str(args.tag),
        min_epochs=int(args.min_epochs),
        patience=int(args.patience),
        min_delta=float(args.min_delta),
        max_epochs=int(args.max_epochs),
        lookback=int(args.lookback),
        lr=args.lr,
        weight_decay=args.weight_decay,
        d_model=args.d_model,
        dropout=args.dropout,
        train_order=args.train_order,
        shuffle_block=int(args.shuffle_block),
        scale_calibration=args.scale_calibration,
        blocks=str(args.blocks),
        options=dict(args.option),
        max_hours=args.max_hours,
        device=str(args.device),
        hardware=str(args.hardware),
        ckpt_every_min=float(args.ckpt_every_min),
        cache_sessions=int(args.cache_sessions),
        threads=int(args.threads),
        gpu_mem_fraction=args.gpu_mem_fraction,
        tools_dir=str(args.tools_dir),
        weights_dir=str(args.weights_dir),
    )


def _install_signal_handlers(flag: threading.Event) -> None:
    def handler(signum: int, _frame: Any) -> None:
        if flag.is_set():
            raise KeyboardInterrupt  # second signal: stop now
        flag.set()
        print(f"[RIVALS-V13] signal {signum}: pausing at the next safe point", flush=True)

    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, handler)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.list:
        for row in catalogue():
            print(json.dumps(row, ensure_ascii=False))
        return EXIT_DONE
    if args.summary:
        for row in summarize_runs(args.out_root):
            print(json.dumps(row, ensure_ascii=False))
        return EXIT_DONE
    from mars_titan.models.rivals_v13.engine import STATUS_DONE, run_rival
    from mars_titan.training.learning_hold import require_learning_allowed

    require_learning_allowed("el entrenamiento de rivales V13")
    cfg = config_from_args(args)
    flag = threading.Event()
    if threading.current_thread() is threading.main_thread():
        _install_signal_handlers(flag)
    try:
        receipt = run_rival(cfg, pause_flag=flag)
    except Exception as exc:  # noqa: BLE001 - report and exit with the error code
        print(
            json.dumps(
                dict(status="error", rival=args.rival, type=type(exc).__name__, message=str(exc)),
                ensure_ascii=False,
            ),
            flush=True,
        )
        traceback.print_exc()
        return EXIT_ERROR
    summary = {
        key: receipt.get(key)
        for key in (
            "status",
            "rival",
            "origin",
            "market",
            "dataset_arm",
            "seed",
            "n_parameters",
            "epochs",
            "best_epoch",
            "best_val_ic",
            "stop_reason",
            "elapsed_total_s",
            "run_dir",
        )
    }
    if receipt.get("status") == STATUS_DONE:
        summary.update(
            val_ic=receipt["val"]["ic"],
            cal_ic=receipt["cal"]["ic"],
            eval_ic=receipt["eval"]["ic"],
            npz=receipt["npz"]["path"],
        )
    from mars_titan.models.rivals_v13.common import json_safe

    print(json.dumps(json_safe(summary), ensure_ascii=False, default=str), flush=True)
    return EXIT_DONE if receipt.get("status") == STATUS_DONE else EXIT_PAUSED


if __name__ == "__main__":
    raise SystemExit(main())

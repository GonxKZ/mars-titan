#!/usr/bin/env python3
"""Single V13 campaign launcher (strict FP32), the same for the DGX GB10 and Colab G4 nodes.

  python scripts/run_family_campaign_v13_fp32.py --node {f1,f2,f3,f4,f5,dgx} \\
      --hardware {rtx_pro_6000,dgx_gb10} --data-root <dir> --out-root <dir> \\
      --campaign-id <id> --relay-hours 22.5 [--workers N] [--ccu-rate X --ccu-budget Y] \\
      [--dry-run] [--only <pattern>] [--max-job-hours H]

Outputs: <out-root>/<campaign-id>/<node>/{status.json,receipts.jsonl,telemetry/,checkpoints/,npz/}.
The implementation lives in src/mars_titan/training/campaign_v13/.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT / "src"), str(REPO_ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from mars_titan.training.campaign_v13.launcher import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())

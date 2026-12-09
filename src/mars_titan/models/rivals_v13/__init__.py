"""External rivals trained on the full V13 dataset under the same rules as our own models.

One launcher (`scripts/run_rivals_v13_fp32.py`) drives every rival through the same steps: all
train sessions, early stopping by validation rank IC, atomic checkpoints with resume, JSONL
telemetry, strict FP32 and the canonical prediction archive read by the audit.
"""

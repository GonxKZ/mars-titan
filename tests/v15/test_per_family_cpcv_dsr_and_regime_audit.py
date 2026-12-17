"""Regression tests for `per_family_cpcv_dsr_and_regime_audit.py` & `run_wave7` security seals.

Covers:
- `[STATIC-P0-01]`: `ZeroCrossFamilyIndependenceAuditor.audit_checkpoint_isolation` never falls
  back to `weights_only=False` and blocks arbitrary pickle `__reduce__` RCE fail-closed.
- `[STATIC-P1-02]`: `scripts/run_wave7_noise_and_variants_gpu_fp32.py` enforces `weights_only=True`
  and never executes unsafe pickle payloads.
"""

from __future__ import annotations

import ast
import importlib.util
import json
import pickle
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from mars_titan.v15.campaigns.per_family_cpcv_dsr_and_regime_audit import (
    CrossFamilyLeakageError,
    ZeroCrossFamilyIndependenceAuditor,
)

_REPO_ROOT = Path(__file__).resolve().parents[2]


class _PickleCanaryExploit:
    """Hostile `__reduce__` payload proving pickle execution does NOT occur."""

    def __init__(self, canary_path: str) -> None:
        self.canary_path = canary_path

    def __reduce__(self) -> tuple[Any, tuple[str]]:
        return (Path.touch, (Path(self.canary_path),))


def _assert_zero_weights_only_false_in_ast(py_path: Path) -> None:
    tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            for kw in node.keywords:
                if (
                    kw.arg == "weights_only"
                    and isinstance(kw.value, ast.Constant)
                    and kw.value.value is False
                ):
                    raise AssertionError(f"Forbidden weights_only=False at {py_path}:{node.lineno}")


def test_static_p0_01_audit_checkpoint_isolation_blocks_pickle_rce_zero_exec(
    tmp_path: Path,
) -> None:
    # 1. Static AST seal: zero `weights_only=False` in both target files!
    _assert_zero_weights_only_false_in_ast(
        _REPO_ROOT / "src/mars_titan/v15/campaigns/per_family_cpcv_dsr_and_regime_audit.py"
    )
    _assert_zero_weights_only_false_in_ast(
        _REPO_ROOT / "scripts/run_wave7_noise_and_variants_gpu_fp32.py"
    )

    # 2. Malicious pickle checkpoint with __reduce__ MUST fail closed with ZERO execution!
    canary = tmp_path / "rce_canary_cpcv.txt"
    bad_pt = tmp_path / "f1_hostile.pt"
    torch.save(
        {
            "family": "F1",
            "model_state_dict": {"w": torch.ones(4, dtype=torch.float32)},
            "exploit": _PickleCanaryExploit(str(canary)),
        },
        bad_pt,
    )

    auditor = ZeroCrossFamilyIndependenceAuditor()
    with pytest.raises(CrossFamilyLeakageError, match="UNSAFE_OR_UNLOADABLE_CHECKPOINT"):
        auditor.audit_checkpoint_isolation({"F1": bad_pt}, fail_closed=True)
    assert not canary.exists(), "Arbitrary pickle __reduce__ executed under fail_closed=True!"

    rep_soft = auditor.audit_checkpoint_isolation({"F1": bad_pt}, fail_closed=False)
    assert rep_soft["verified"] is False
    assert rep_soft["violation_count"] >= 1
    assert any("UNSAFE_OR_UNLOADABLE_CHECKPOINT" in v for v in rep_soft["violations"])
    assert not canary.exists(), "Arbitrary pickle __reduce__ executed under fail_closed=False!"

    # 3. Clean safe weights_only=True checkpoint still passes with 0 violations!
    good_pt = tmp_path / "f1_clean.pt"
    torch.save(
        {
            "family": "F1",
            "model_state_dict": {"trunk.weight": torch.arange(4, dtype=torch.float32)},
        },
        good_pt,
    )
    rep_ok = auditor.audit_checkpoint_isolation({"F1": good_pt}, fail_closed=True)
    assert rep_ok["verified"] is True
    assert rep_ok["violation_count"] == 0


def test_static_p1_02_wave7_panel_loader_blocks_pickle_rce(tmp_path: Path) -> None:
    script_path = _REPO_ROOT / "scripts/run_wave7_noise_and_variants_gpu_fp32.py"
    spec = importlib.util.spec_from_file_location("run_wave7_noise_mod_test", script_path)
    assert spec is not None and spec.loader is not None
    w7_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(w7_mod)

    d3_dir = tmp_path / "d3_us"
    d3_dir.mkdir()
    (d3_dir / "manifest.json").write_text(
        json.dumps({"market": "US", "max_epoch_day": 18627}, allow_nan=False),
        encoding="utf-8",
    )
    np.savez(
        d3_dir / "universe_index_US.npz",
        session_epochs=np.array([17000], dtype=np.int32),
        tickers=np.array(["AAA"]),
    )
    np.save(d3_dir / "noise_purity_features.npy", np.zeros((1, 1, 16), dtype=np.float32))

    canary = tmp_path / "rce_canary_wave7.txt"
    hostile_panel = tmp_path / "hostile_panel.pt"
    torch.save(
        {
            "session_epochs": torch.tensor([17000], dtype=torch.int32),
            "tickers": ["AAA"],
            "exploit": _PickleCanaryExploit(str(canary)),
        },
        hostile_panel,
    )

    with pytest.raises((pickle.UnpicklingError, RuntimeError)):
        w7_mod.build_full_history_splits_from_panel(
            market="US",
            panel_pt=hostile_panel,
            full_d3_mkt_dir=d3_dir,
            include_noise_purity=False,
        )
    assert not canary.exists(), "Arbitrary pickle __reduce__ executed in Wave 7 loader!"

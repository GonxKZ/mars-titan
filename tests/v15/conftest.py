"""Pytest session/function fixtures for strict pure IEEE-754 FP32 (#1934) under tests/v15/.

All V15 production modules are clean-boot knob-pure at import time (zero global PyTorch
``fp32_precision`` / ``allow_tf32`` side effects on ``import``). Clean-boot subprocess tests
spawn fresh Python processes that do not load this ``conftest.py``, so import-purity probes
still observe virgin PyTorch defaults. In-process unit/property tests receive an explicit
9-knob ``enforce_strict_ieee_fp32_knobs()`` baseline before and after each test, with safe
mixed-API reset so failure-injection tests leave zero cross-test drift.
"""

from __future__ import annotations

from collections.abc import Iterator

import pytest
import torch

from mars_titan.ops.blackwell_async_concurrency import (
    _iter_fp32_precision_nodes,
    enforce_strict_ieee_fp32_knobs,
)


def _reset_and_enforce_strict_ieee_fp32() -> None:
    """Reset PyTorch 2.14 ``fp32_precision`` nodes safely, then lock all 9 knobs to ``'ieee'``."""
    for _label, node in _iter_fp32_precision_nodes():
        if node is None:
            continue
        try:
            node.fp32_precision = "none"
        except (AttributeError, RuntimeError):
            continue
    enforce_strict_ieee_fp32_knobs()
    if torch.get_default_dtype() != torch.float32:
        torch.set_default_dtype(torch.float32)


@pytest.fixture(autouse=True)
def _v15_strict_ieee_fp32_baseline() -> Iterator[None]:
    """Explicitly lock all 9 PyTorch IEEE FP32 knobs around every in-process V15 test."""
    _reset_and_enforce_strict_ieee_fp32()
    try:
        yield
    finally:
        _reset_and_enforce_strict_ieee_fp32()

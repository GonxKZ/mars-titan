"""Comprehensive unit, adversarial, security & Hypothesis property tests for V15 observability."""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
import os
import random
import subprocess
import sys
import threading
import warnings
from collections import deque
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st
from torch import nn

from mars_titan.v15.contracts.types import (
    SEAL_CUTOFF_TS_NS,
    DataMode,
    HorizonId,
    InstrumentType,
    MarketId,
    SealViolationError,
)
from mars_titan.v15.tier_b.regime_killswitch_ttt import (
    KillSwitchDecision,
    MacroVolRegime,
    RegimeAlertLevel,
)
from mars_titan.v15.tier_b.v15_observability_traces import (
    CANONICAL_DATA_SOURCES,
    CANONICAL_FIVE_FAMILIES,
    GENESIS_HASH,
    IEEE_TAG_NAN,
    IEEE_TAG_NEG_INF,
    IEEE_TAG_POS_INF,
    LEGAL_FM8_PARTITION_IDS,
    MODE_B_CUTOFF_TS_NS,
    PRESENCE_ERA_ABSENT,
    PRESENCE_FRESH,
    PRESENCE_STALE_PIT,
    REDACTED_SENTINEL,
    AnomalyCircuitBreaker,
    AttentionStabilityObserver,
    CircuitBreakerConfig,
    CircuitBreakerTrippedError,
    DataSourceQualityObserver,
    GradientWeightObserver,
    HardwareSlotMonitor,
    HashChainedTraceLedger,
    ModeBLeakBreakerError,
    MoERouterObserver,
    NeumaierAccumulatorFP64,
    NonFiniteJsonError,
    OnlineWelfordFP64,
    PathSecurityError,
    PostTrainRLObserver,
    PrecisionBreach1934Error,
    PrecisionBreachBreakerError,
    RLStepMetrics,
    RungId,
    SecurityViolationError,
    SingleZeroWakeUpMonitor,
    SlotPolicyError,
    StepTelemetryCollector,
    StepTelemetryConfig,
    StrictFP32AutogradGuard,
    SymplecticSO2Observer,
    TraceLedgerConfig,
    TraceMode,
    TraceSummaryAggregator,
    TriggerCode,
    UncertaintyCalibrationObserver,
    assert_canonical_family_id,
    assert_module_params_fp32,
    assert_strict_ieee_fp32_runtime,
    assert_tensor_fp32,
    attach_fp32_module_hooks,
    canonical_json_dumps,
    canonical_json_loads,
    coerce_rung_id,
    coerce_trace_mode,
    compute_param_grad_digest,
    enforce_strict_ieee_fp32,
    guard_fp32_forward_backward,
    parse_utc_ts_ns,
    redact_secrets,
    snapshot_precision_policy_1934,
    validate_data_source,
    validate_fm8_bucket,
    validate_horizon_code,
    validate_mode_timestamp_ns,
    validate_safe_path,
    validate_slot_policy,
    verify_forensic_snapshot,
    verify_rotated_trace_ledgers,
    verify_trace_ledger,
)

# ---------------------------------------------------------------------------
# Helpers & Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _restore_ieee_fp32_policy() -> None:
    enforce_strict_ieee_fp32()
    yield
    enforce_strict_ieee_fp32()


def _make_fixed_clock(start_sec: int = 0):
    counter = {"n": start_sec}

    def _tick() -> str:
        idx = counter["n"]
        counter["n"] += 1
        t = dt.datetime(2023, 6, 15, 12, 0, 0, tzinfo=dt.UTC) + dt.timedelta(seconds=idx)
        return t.strftime("%Y-%m-%dT%H:%M:%S.%fZ")

    return _tick


def _make_killswitch_decision(
    *, alert: RegimeAlertLevel, gross_cap: float = 1.0
) -> KillSwitchDecision:
    return KillSwitchDecision(
        decision_ts_ns=SEAL_CUTOFF_TS_NS - 86_400_000_000_000,
        step_index=1,
        ttt_lr_scale=1.0 if alert == RegimeAlertLevel.NORMAL else 0.0,
        gross_exposure_cap=gross_cap,
        regime_alert_level=alert,
        combined_stress=0.1 if alert == RegimeAlertLevel.NORMAL else 0.9,
        s_edet=0.0,
        s_turb=0.0,
        s_entropy=0.0,
        s_conf=0.0,
        edet_sr_max_ratio=0.1,
        edet_last_e_value=1.0,
        edet_alarm_active=(alert != RegimeAlertLevel.NORMAL),
        turbulence_d=1.0,
        turbulence_zscore=0.0,
        router_entropy_norm=0.9,
        conformal_risk_ucb=0.05,
        conformal_violation=False,
        flash_crash_triggered=False,
        dominant_channel="none",
        n_pending_immature=0,
        conformal_online_threshold=0.1,
    )


# ---------------------------------------------------------------------------
# 1. Canonical Contracts, Slot Policy, Horizons, FM-8, Mode A/B
# ---------------------------------------------------------------------------


def test_canonical_families_horizons_fm8_and_slots() -> None:
    assert CANONICAL_FIVE_FAMILIES == ("F1", "F2", "F3", "F4", "F5")
    for fam in CANONICAL_FIVE_FAMILIES:
        assert_canonical_family_id(fam)
    for bad_fam in ("F0", "F6", "f1", " F1 ", "OMNI", "", 1, None):
        with pytest.raises((ValueError, TypeError)):
            assert_canonical_family_id(bad_fam)  # type: ignore[arg-type]

    # Canonical H_O2O vs forbidden O20 typo
    assert validate_horizon_code("H_O2O") == "H_O2O"
    assert validate_horizon_code(HorizonId.H_O2O) == "H_O2O"
    for typo in ("O20", "H_O20", "o20", "h_o20"):
        with pytest.raises(ValueError, match="H_O2O"):
            validate_horizon_code(typo)
    with pytest.raises(ValueError):
        validate_horizon_code("H_99Y")

    # Legal FM-8 codes
    assert sorted(LEGAL_FM8_PARTITION_IDS) == [17, 18, 22, 23, 35, 38, 39, 52, 53]
    for code in LEGAL_FM8_PARTITION_IDS:
        assert validate_fm8_bucket(code) == code
    assert validate_fm8_bucket((MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US)) == 17
    for bad_code in (-1, 0, 16, 19, 33, 54, 999):
        with pytest.raises(ValueError, match="ILLEGAL_FM8"):
            validate_fm8_bucket(bad_code)
    for bad_type in (True, False, 17.0, "17"):
        with pytest.raises(TypeError):
            validate_fm8_bucket(bad_type)

    # Strict 2-slot policy
    assert validate_slot_policy(0, 1) == (0, 1)
    assert validate_slot_policy(0, 2) == (0, 2)
    assert validate_slot_policy(1, 2) == (1, 2)
    for sid, mp in (
        (2, 2),
        (2, 3),
        (-1, 2),
        (1, 1),
        (0, 0),
        (0, 3),
        (True, 2),
        (False, 2),
        (0, True),
        (0.0, 2),
    ):
        with pytest.raises(SlotPolicyError):
            validate_slot_policy(sid, mp)

    # Rung & Mode coercion + Mode A boundary
    assert coerce_rung_id("rung1") == RungId.RUNG1
    assert coerce_rung_id("rung3") == RungId.RUNG3
    with pytest.raises(ValueError):
        coerce_rung_id("rung4")

    assert coerce_trace_mode("mode_a_dev") == TraceMode.MODE_A_DEV
    assert coerce_trace_mode(DataMode.MODE_A_PRE2024) == TraceMode.MODE_A_DEV
    assert coerce_trace_mode("mode_b_sealed") == TraceMode.MODE_B_SEALED
    assert coerce_trace_mode(DataMode.MODE_B_LIVE_T0) == TraceMode.MODE_B_SEALED
    with pytest.raises(ValueError):
        coerce_trace_mode("mode_c")

    assert validate_mode_timestamp_ns(MODE_B_CUTOFF_TS_NS - 1, "mode_a_dev") == (
        MODE_B_CUTOFF_TS_NS - 1
    )
    with pytest.raises(SealViolationError):
        validate_mode_timestamp_ns(MODE_B_CUTOFF_TS_NS, "mode_a_dev")
    with pytest.raises(SealViolationError):
        validate_mode_timestamp_ns(MODE_B_CUTOFF_TS_NS + 1, "mode_a_dev")
    assert validate_mode_timestamp_ns(MODE_B_CUTOFF_TS_NS, "mode_b_sealed") == MODE_B_CUTOFF_TS_NS

    # Naive datetime rejected
    with pytest.raises(ValueError, match="Naive"):
        parse_utc_ts_ns(dt.datetime(2023, 1, 1, 0, 0, 0))
    with pytest.raises(ValueError, match="explicit UTC"):
        parse_utc_ts_ns("2023-01-01T00:00:00")
    assert parse_utc_ts_ns("2024-01-01T00:00:00Z") == MODE_B_CUTOFF_TS_NS

    for src in CANONICAL_DATA_SOURCES:
        assert validate_data_source(src) == src
    with pytest.raises(ValueError, match="INVALID_DATA_SOURCE"):
        validate_data_source("unknown_feed")


# ---------------------------------------------------------------------------
# 2. #1934 Pure IEEE FP32 Runtime & Forward/Backward Autograd Guards
# ---------------------------------------------------------------------------


def test_1934_runtime_policy_guards() -> None:
    snap = assert_strict_ieee_fp32_runtime()
    assert snap["compliant"] is True
    assert snap["violations"] == []

    # Autocast breach
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        with pytest.raises(PrecisionBreach1934Error, match="autocast"):
            assert_strict_ieee_fp32_runtime()

    # matmul TF32 breach
    try:
        torch.backends.cuda.matmul.allow_tf32 = True
        with pytest.raises(PrecisionBreach1934Error, match="allow_tf32"):
            assert_strict_ieee_fp32_runtime()
    finally:
        torch.backends.cuda.matmul.allow_tf32 = False

    # cudnn TF32 breach
    try:
        torch.backends.cudnn.allow_tf32 = True
        with pytest.raises(PrecisionBreach1934Error, match="cudnn.allow_tf32"):
            assert_strict_ieee_fp32_runtime()
    finally:
        torch.backends.cudnn.allow_tf32 = False

    # float32_matmul_precision breach
    try:
        torch.set_float32_matmul_precision("high")
        with pytest.raises(PrecisionBreach1934Error, match="float32_matmul_precision"):
            assert_strict_ieee_fp32_runtime()
    finally:
        torch.set_float32_matmul_precision("highest")

    # default_dtype breach (float16, bfloat16, float64)
    for bad_dt in (torch.float16, torch.bfloat16, torch.float64):
        try:
            torch.set_default_dtype(bad_dt)
            with pytest.raises(PrecisionBreach1934Error, match="default_dtype"):
                assert_strict_ieee_fp32_runtime()
        finally:
            torch.set_default_dtype(torch.float32)

    assert snapshot_precision_policy_1934()["compliant"] is True


def test_1934_tensor_module_and_backward_autograd_guards() -> None:
    assert_tensor_fp32(torch.zeros(4, dtype=torch.float32))
    assert_tensor_fp32(torch.zeros(4, dtype=torch.float64), allow_fp64=True)
    with pytest.raises(PrecisionBreach1934Error):
        assert_tensor_fp32(torch.zeros(4, dtype=torch.float64), allow_fp64=False)
    for bad_dt in (torch.float16, torch.bfloat16):
        with pytest.raises(PrecisionBreach1934Error):
            assert_tensor_fp32(torch.zeros(4, dtype=bad_dt))
    fp8 = getattr(torch, "float8_e4m3fn", None)
    if fp8 is not None:
        with pytest.raises(PrecisionBreach1934Error):
            assert_tensor_fp32(torch.zeros(4, dtype=torch.float32).to(fp8))

    mod_bad = nn.Linear(4, 2, dtype=torch.bfloat16)
    with pytest.raises(PrecisionBreach1934Error):
        assert_module_params_fp32(mod_bad)

    mod_buf = nn.Linear(4, 2, dtype=torch.float32)
    mod_buf.register_buffer("bad_half", torch.zeros(2, dtype=torch.float16))
    with pytest.raises(PrecisionBreach1934Error, match="buffer"):
        assert_module_params_fp32(mod_buf)

    # Autograd guard catches TF32 flipped BETWEEN forward() and backward()
    mod = nn.Linear(4, 2, dtype=torch.float32)
    x = torch.randn(3, 4, dtype=torch.float32)  # requires_grad=False!
    y = guard_fp32_forward_backward(mod(x), module=mod)
    loss = y.sum()
    try:
        torch.backends.cuda.matmul.allow_tf32 = True
        with pytest.raises(PrecisionBreach1934Error, match="allow_tf32"):
            loss.backward()
    finally:
        torch.backends.cuda.matmul.allow_tf32 = False

    # Module hook catches autocast inside backward() AND trips circuit breaker
    breaker = AnomalyCircuitBreaker(CircuitBreakerConfig(strict_raise=True))
    mod2 = nn.Linear(4, 2, dtype=torch.float32)
    with attach_fp32_module_hooks(mod2, breaker=breaker, step_getter=lambda: 7, family="F1"):
        out = mod2(torch.randn(2, 4, dtype=torch.float32))
        loss2 = out.sum()
        with torch.amp.autocast("cpu", dtype=torch.bfloat16):
            with pytest.raises(PrecisionBreachBreakerError) as exc_info:
                loss2.backward()
    assert exc_info.value.event.trigger_code == TriggerCode.PRECISION_BREACH_1934
    assert exc_info.value.event.step == 7


# ---------------------------------------------------------------------------
# 3. Security Hardening: Symlinks, Path Traversal, FIFO, Secret Redaction, JSON
# ---------------------------------------------------------------------------


def test_security_symlink_traversal_and_fifo_refusal(tmp_path: Path) -> None:
    real_file = tmp_path / "real.jsonl"
    real_file.write_text("", encoding="utf-8")

    # Direct file symlink
    link_file = tmp_path / "link.jsonl"
    link_file.symlink_to(real_file)
    with pytest.raises(PathSecurityError):
        validate_safe_path(link_file, allowed_root=tmp_path)
    with pytest.raises(PathSecurityError):
        HashChainedTraceLedger(
            TraceLedgerConfig(run_id="r1", path=link_file, allowed_root=tmp_path)
        )

    # Dangling symlink
    dangling = tmp_path / "dangling.jsonl"
    dangling.symlink_to(tmp_path / "does_not_exist.jsonl")
    with pytest.raises(PathSecurityError):
        validate_safe_path(dangling, allowed_root=tmp_path)

    # Parent directory symlink
    real_dir = tmp_path / "real_dir"
    real_dir.mkdir()
    link_dir = tmp_path / "link_dir"
    link_dir.symlink_to(real_dir)
    with pytest.raises(PathSecurityError):
        validate_safe_path(link_dir / "trace.jsonl", allowed_root=tmp_path)

    # Symlink allowed_root
    with pytest.raises(PathSecurityError):
        validate_safe_path(real_dir / "trace.jsonl", allowed_root=link_dir)

    # .. path traversal (POSIX & backslash), null byte, control char, root escape
    for bad in (
        f"{tmp_path}/../escape.jsonl",
        f"{tmp_path}/sub/../trace.jsonl",
        f"{tmp_path}\\..\\escape.jsonl",
        f"{tmp_path}/bad\x00.jsonl",
        f"{tmp_path}/bad\n.jsonl",
        "",
    ):
        with pytest.raises(PathSecurityError):
            validate_safe_path(bad, allowed_root=tmp_path)

    other_dir = tmp_path.parent / "outside_trace.jsonl"
    with pytest.raises(PathSecurityError):
        validate_safe_path(other_dir, allowed_root=real_dir)

    # Non-regular FIFO rejected
    fifo = tmp_path / "pipe.jsonl"
    os.mkfifo(fifo)
    with pytest.raises(PathSecurityError):
        validate_safe_path(fifo, allowed_root=tmp_path)

    # Symlink at rotation target refused
    rot_target = real_dir / "seg.rot000001.jsonl"
    rot_target.symlink_to(real_file)
    ledger = HashChainedTraceLedger(
        TraceLedgerConfig(
            run_id="rot-sec",
            path=real_dir / "seg.jsonl",
            allowed_root=real_dir,
            max_entries_per_file=1,
        )
    )
    try:
        ledger.append("ev", {"x": 1})
        with pytest.raises(PathSecurityError):
            ledger.append("ev", {"x": 2})
    finally:
        ledger.close()

    # Invalid run_id with traversal / whitespace rejected
    for bad_run in ("../evil", "a/b", "run with space", ""):
        with pytest.raises(SecurityViolationError):
            TraceLedgerConfig(run_id=bad_run)


def test_secret_redaction_preserves_ml_token_counters() -> None:
    payload = {
        "api_key": "super-secret-1",
        "API-Key": "super-secret-2",
        "token": "tok-abc-123",
        "access_token": "acc-xyz",
        "password": "hunter2",
        "client_secret": "s3cr3t",
        "private_key": "priv",
        "authorization": "Basic xyz",
        "nested": [{"cookie": "sid=999", "note": "ghp_123456789012345678901234567890"}],
        "aws_msg": "leaked AKIAIOSFODNN7EXAMPLE in string",
        "openai_msg": "sk-proj_abcdefghijklmnopqrstuvwxyz1234",
        "bearer_msg": "Bearer eyJhbGciOiJIUzI1NiJ9.abcdef123456",
        "pem_msg": "-----BEGIN RSA PRIVATE KEY-----\nabc",
        # Legitimate ML metrics that MUST survive intact!
        "n_tokens": 512,
        "token_count": 1024,
        "active_tokens": 480,
        "tokens_per_sec": 12345.5,
        "fresh_tokens": 400,
        "loss": 0.123,
    }
    red = redact_secrets(payload)
    for k in (
        "api_key",
        "API-Key",
        "token",
        "access_token",
        "password",
        "client_secret",
        "private_key",
        "authorization",
    ):
        assert red[k] == REDACTED_SENTINEL
    assert red["nested"][0]["cookie"] == REDACTED_SENTINEL
    assert red["nested"][0]["note"] == REDACTED_SENTINEL
    assert red["aws_msg"] == REDACTED_SENTINEL
    assert red["openai_msg"] == REDACTED_SENTINEL
    assert red["bearer_msg"] == REDACTED_SENTINEL
    assert red["pem_msg"] == REDACTED_SENTINEL

    assert red["n_tokens"] == 512
    assert red["token_count"] == 1024
    assert red["active_tokens"] == 480
    assert red["tokens_per_sec"] == 12345.5
    assert red["fresh_tokens"] == 400
    assert red["loss"] == 0.123

    # Depth DoS guard
    deep: dict = {}
    cur = deep
    for _ in range(80):
        nxt: dict = {}
        cur["a"] = nxt
        cur = nxt
    with pytest.raises(SecurityViolationError, match="depth"):
        redact_secrets(deep)


def test_strict_canonical_json_nonfinite_and_duplicate_keys() -> None:
    dumped = canonical_json_dumps(
        {"z": -0.0, "a": float("nan"), "b": float("inf"), "c": float("-inf")},
        nonfinite_mode="tag",
    )
    parsed = canonical_json_loads(dumped)
    assert parsed == {"a": IEEE_TAG_NAN, "b": IEEE_TAG_POS_INF, "c": IEEE_TAG_NEG_INF, "z": 0.0}
    assert "-0.0" not in dumped

    # Literal tagged string escaped without colliding with actual NaN tag
    esc = canonical_json_dumps({"real": float("nan"), "lit": IEEE_TAG_NAN}, nonfinite_mode="tag")
    parsed_esc = canonical_json_loads(esc)
    assert parsed_esc["real"] == IEEE_TAG_NAN
    assert parsed_esc["lit"] != IEEE_TAG_NAN

    # Reject mode
    for nf in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(NonFiniteJsonError):
            canonical_json_dumps({"x": nf}, nonfinite_mode="reject")

    # Strict parser rejects raw NaN / Infinity / -Infinity and duplicate keys
    for bad_json in ('{"x":NaN}', '{"x":Infinity}', '{"x":-Infinity}'):
        with pytest.raises(NonFiniteJsonError):
            canonical_json_loads(bad_json)
    with pytest.raises(ValueError, match="Duplicate"):
        canonical_json_loads('{"a":1,"a":2}')


# ---------------------------------------------------------------------------
# 4. Hash-Chained Structured JSONL Trace Ledger
# ---------------------------------------------------------------------------


def test_hash_chained_ledger_formula_tamper_truncation_and_reorder(tmp_path: Path) -> None:
    log_path = tmp_path / "trace.jsonl"
    clock = _make_fixed_clock()
    with HashChainedTraceLedger(
        TraceLedgerConfig(
            run_id="run-001",
            rung="rung2",
            mode="mode_a_dev",
            slot_id=1,
            max_parallel=2,
            path=log_path,
            allowed_root=tmp_path,
            ring_buffer_size=3,
            deterministic_clock=clock,
        )
    ) as ledger:
        entries = [
            ledger.append(
                "step_telemetry",
                {"step": i, "loss": 1.0 / (i + 1), "api_key": f"secret-{i}", "n_tokens": 64},
            )
            for i in range(5)
        ]
        # Bounded ring buffer keeps only last 3
        ring = ledger.ring_snapshot()
        assert [e["seq"] for e in ring] == [2, 3, 4]
        assert ledger.ring_snapshot(2)[0]["seq"] == 3

    # Independent cryptographic formula verification
    raw_lines = log_path.read_text(encoding="utf-8").splitlines()
    assert len(raw_lines) == 5
    prev = GENESIS_HASH
    for idx, line in enumerate(raw_lines):
        assert "secret-" not in line
        obj = json.loads(line)
        assert obj["seq"] == idx
        assert obj["slot_id"] == 1
        assert obj["max_parallel"] == 2
        assert obj["rung"] == "rung2"
        assert obj["mode"] == "mode_a_dev"
        assert obj["payload"]["api_key"] == REDACTED_SENTINEL
        assert obj["payload"]["n_tokens"] == 64
        body = {k: v for k, v in obj.items() if k != "entry_hash"}
        canon_body = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        expected = hashlib.sha256((prev + "\n" + canon_body).encode("utf-8")).hexdigest()
        assert obj["entry_hash"] == expected
        assert entries[idx]["entry_hash"] == expected
        prev = expected

    ver = verify_trace_ledger(log_path, allowed_root=tmp_path)
    assert ver.ok is True
    assert ver.entry_count == 5
    assert ver.first_bad_line is None
    assert ver.head_hash == prev
    assert ver.last_valid_seq == 4

    orig_bytes = log_path.read_bytes()

    # Truncated tail: remove only the trailing newline
    no_nl = tmp_path / "no_nl.jsonl"
    no_nl.write_bytes(orig_bytes[:-1])
    v_nl = verify_trace_ledger(no_nl, allowed_root=tmp_path)
    assert v_nl.ok is False
    assert v_nl.first_bad_line == 5
    assert v_nl.reason == "TRUNCATED_LINE_MISSING_NEWLINE"

    # Mid-JSON truncated tail
    cut = tmp_path / "cut.jsonl"
    cut.write_bytes(orig_bytes[:-25] + b"\n")
    v_cut = verify_trace_ledger(cut, allowed_root=tmp_path)
    assert v_cut.ok is False
    assert v_cut.first_bad_line == 5
    assert v_cut.reason == "MALFORMED_JSON"

    # Reordered lines (swap line 2 and line 3)
    swapped = tmp_path / "swapped.jsonl"
    lines_b = orig_bytes.splitlines(keepends=True)
    lines_b[1], lines_b[2] = lines_b[2], lines_b[1]
    swapped.write_bytes(b"".join(lines_b))
    v_sw = verify_trace_ledger(swapped, allowed_root=tmp_path)
    assert v_sw.ok is False
    assert v_sw.first_bad_line == 2
    assert v_sw.reason == "SEQ_DISCONTINUITY"

    # Single-character payload tamper on line 3
    tampered = tmp_path / "tampered.jsonl"
    t_lines = orig_bytes.splitlines(keepends=True)
    t_lines[2] = t_lines[2].replace(b'"n_tokens":64', b'"n_tokens":65')
    tampered.write_bytes(b"".join(t_lines))
    v_t = verify_trace_ledger(tampered, allowed_root=tmp_path)
    assert v_t.ok is False
    assert v_t.first_bad_line == 3
    assert v_t.reason == "ENTRY_HASH_MISMATCH"

    # Whitespace tamper caught by canonical line verification
    ws = tmp_path / "ws.jsonl"
    w_lines = orig_bytes.splitlines(keepends=True)
    w_lines[1] = w_lines[1].replace(b'"n_tokens":64', b'"n_tokens": 64')
    ws.write_bytes(b"".join(w_lines))
    v_ws = verify_trace_ledger(ws, allowed_root=tmp_path)
    assert v_ws.ok is False
    assert v_ws.first_bad_line == 2
    assert v_ws.reason == "NON_CANONICAL_ENCODING"

    # Raw NaN / Infinity injection detected
    nan_inj = tmp_path / "nan.jsonl"
    n_lines = orig_bytes.splitlines(keepends=True)
    n_lines[0] = n_lines[0].replace(b'"loss":1.0', b'"loss":NaN')
    nan_inj.write_bytes(b"".join(n_lines))
    v_nan = verify_trace_ledger(nan_inj, allowed_root=tmp_path)
    assert v_nan.ok is False
    assert v_nan.first_bad_line == 1
    assert v_nan.reason == "NONFINITE_JSON_CONSTANT"

    # Duplicate key injection detected
    dup_inj = tmp_path / "dup.jsonl"
    d_lines = orig_bytes.splitlines(keepends=True)
    d_lines[0] = d_lines[0].replace(b'"n_tokens":64', b'"n_tokens":64,"n_tokens":64')
    dup_inj.write_bytes(b"".join(d_lines))
    v_dup = verify_trace_ledger(dup_inj, allowed_root=tmp_path)
    assert v_dup.ok is False
    assert v_dup.first_bad_line == 1
    assert v_dup.reason == "DUPLICATE_JSON_KEY"

    # Invalid UTF-8 byte detected
    bad_utf = tmp_path / "bad_utf.jsonl"
    u_lines = orig_bytes.splitlines(keepends=True)
    u_lines[3] = b"\xff\xfe" + u_lines[3]
    bad_utf.write_bytes(b"".join(u_lines))
    v_utf = verify_trace_ledger(bad_utf, allowed_root=tmp_path)
    assert v_utf.ok is False
    assert v_utf.first_bad_line == 4
    assert v_utf.reason == "INVALID_UTF8"


def test_ledger_rotation_resume_atomic_and_multithreaded(tmp_path: Path) -> None:
    # Rotation with multi-segment chain verification
    rot_file = tmp_path / "rot.jsonl"
    with HashChainedTraceLedger(
        TraceLedgerConfig(
            run_id="rot-run",
            path=rot_file,
            allowed_root=tmp_path,
            max_entries_per_file=3,
            max_rotated_files=5,
            fsync_on_write=True,
        )
    ) as ledger:
        for i in range(10):
            ledger.append("tick", {"i": i, "val": float("nan") if i == 4 else float(i)})
        segments = ledger.all_segment_paths
        assert len(segments) == 4  # 3 + 3 + 3 + 1

    v_all = verify_rotated_trace_ledgers(segments, allowed_root=tmp_path)
    assert v_all.ok is True
    assert v_all.entry_count == 10
    assert v_all.last_valid_seq == 9

    # Tamper segment 2 -> caught by multi-segment verifier
    seg2_bytes = segments[1].read_bytes()
    segments[1].write_bytes(seg2_bytes.replace(b'"i":3', b'"i":9'))
    v_bad = verify_rotated_trace_ledgers(segments, allowed_root=tmp_path)
    assert v_bad.ok is False
    assert v_bad.path == str(segments[1])
    assert v_bad.first_bad_line == 1

    # Atomic write + resume + fail-closed on corrupted resume
    atom_file = tmp_path / "atomic.jsonl"
    with HashChainedTraceLedger(
        TraceLedgerConfig(
            run_id="atom",
            path=atom_file,
            allowed_root=tmp_path,
            atomic_write=True,
            fsync_on_write=True,
        )
    ) as l1:
        l1.append("a", {"k": 1})
        l1.append("a", {"k": 2})
    with HashChainedTraceLedger(
        TraceLedgerConfig(run_id="atom", path=atom_file, allowed_root=tmp_path, resume=True)
    ) as l2:
        l2.append("a", {"k": 3})
    v_atom = verify_trace_ledger(atom_file, allowed_root=tmp_path)
    assert v_atom.ok is True and v_atom.entry_count == 3

    atom_file.write_bytes(atom_file.read_bytes()[:-1])
    with pytest.raises(ValueError, match="corrupted"):
        HashChainedTraceLedger(
            TraceLedgerConfig(run_id="atom", path=atom_file, allowed_root=tmp_path, resume=True)
        )

    # Multi-threaded concurrent appends keep chain intact
    mt_file = tmp_path / "mt.jsonl"
    with HashChainedTraceLedger(
        TraceLedgerConfig(run_id="mt", path=mt_file, allowed_root=tmp_path)
    ) as mt_ledger:

        def _worker(tid: int) -> None:
            for j in range(40):
                mt_ledger.append("mt_ev", {"tid": tid, "j": j})

        threads = [threading.Thread(target=_worker, args=(t,)) for t in range(4)]
        for th in threads:
            th.start()
        for th in threads:
            th.join()
    v_mt = verify_trace_ledger(mt_file, allowed_root=tmp_path)
    assert v_mt.ok is True and v_mt.entry_count == 160


# ---------------------------------------------------------------------------
# 5. OnlineWelfordFP64 & NeumaierAccumulatorFP64 Numerical Stability
# ---------------------------------------------------------------------------


def test_welford_1e16_shift_overflow_merge_and_quantiles() -> None:
    # Classic catastrophic cancellation where BOTH naive E[x^2]-E[x]^2 AND plain Welford fail!
    base = 1e16
    xs = [base, base + 2.0, base + 2.0, base + 2.0]
    w = OnlineWelfordFP64()
    w.update_batch(xs)
    assert w.count == 4
    assert w.variance(ddof=0) == pytest.approx(0.75, abs=1e-14)
    assert w.variance(ddof=1) == pytest.approx(1.0, abs=1e-14)
    hi, lo = w.mean_dd
    assert Fraction(hi) + Fraction(lo) == Fraction(base) + Fraction(3, 2)

    xs2 = [base + 0.0, base + 2.0, base + 4.0, base + 6.0]
    w2 = OnlineWelfordFP64()
    w2.update_batch(xs2)
    assert w2.variance(ddof=0) == pytest.approx(5.0, abs=1e-14)
    hi2, lo2 = w2.mean_dd
    assert Fraction(hi2) + Fraction(lo2) == Fraction(base) + Fraction(3)

    # Split merge across different anchors at 1e16
    wa, wb = OnlineWelfordFP64(), OnlineWelfordFP64()
    wa.update_batch(xs[:2])
    wb.update_batch(xs[2:])
    wa.merge(wb)
    assert wa.variance(ddof=1) == pytest.approx(1.0, abs=1e-14)
    hia, loa = wa.mean_dd
    assert Fraction(hia) + Fraction(loa) == Fraction(base) + Fraction(3, 2)

    # Extreme overflow [-1e308, +1e308] never produces NaN
    w_ov = OnlineWelfordFP64()
    w_ov.update(-1e308)
    w_ov.update(1e308)
    assert not math.isnan(w_ov.mean)
    assert w_ov.mean == pytest.approx(0.0, abs=1e293)

    # Quantile sketch accuracy & zero RNG touch
    py_rng = random.getstate()
    np_rng = np.random.get_state()
    wq = OnlineWelfordFP64(quantile_bins=128)
    for k in range(2001):
        wq.update(float(k))
    assert wq.quantile(0.0) == 0.0
    assert wq.quantile(1.0) == 2000.0
    assert abs(wq.quantile(0.5) - 1000.0) <= 30.0
    assert abs(wq.quantile(0.95) - 1900.0) <= 30.0
    assert random.getstate() == py_rng
    assert np.array_equal(np.random.get_state()[1], np_rng[1])

    # Neumaier sum on 1 + 1e100 + 1 - 1e100 == 2.0 (naive float sum gives 0.0!)
    acc = NeumaierAccumulatorFP64()
    for v in (1.0, 1e100, 1.0, -1e100):
        acc.add(v)
    assert acc.value == 2.0

    # strict_finite=False ignores non-finite without poisoning stats
    wnf = OnlineWelfordFP64(strict_finite=False)
    wnf.update_batch([1.0, float("nan"), 3.0, float("inf")])
    assert wnf.count == 2
    assert wnf.nonfinite_count == 2
    assert wnf.mean == 2.0
    with pytest.raises(ValueError, match="non-finite"):
        OnlineWelfordFP64(strict_finite=True).update(float("nan"))


# ---------------------------------------------------------------------------
# 6. StepTelemetryCollector: enabled=False 0.000e+00 Perturbation & Zero-Sync
# ---------------------------------------------------------------------------


def _run_tiny_train_loop(device: torch.device, collector: StepTelemetryCollector | None):
    random.seed(12345)
    np.random.seed(12345)
    torch.manual_seed(12345)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(12345)

    model = nn.Sequential(nn.Linear(8, 16), nn.SiLU(), nn.Linear(16, 4)).to(device)
    opt = torch.optim.SGD(model.parameters(), lr=0.05)
    losses = []
    for step in range(6):
        x = torch.randn(4, 8, device=device, dtype=torch.float32)
        y = torch.randn(4, 4, device=device, dtype=torch.float32)
        opt.zero_grad(set_to_none=True)
        if collector is not None:
            with collector.phase_timer("fwd"):
                pred = model(x)
                loss = ((pred - y) ** 2).mean()
            with collector.phase_timer("bwd"):
                loss.backward()
            with collector.phase_timer("opt"):
                opt.step()
            collector.record_step(
                step=step,
                module=model,
                tensor_scalars={"loss": loss.detach()},
                family="F1",
                fm8_bucket=17,
                batch_samples=4,
            )
        else:
            pred = model(x)
            loss = ((pred - y) ** 2).mean()
            loss.backward()
            opt.step()
        losses.append(loss.detach().cpu())

    params = [p.detach().cpu().clone() for p in model.parameters()]
    grads = [p.grad.detach().cpu().clone() for p in model.parameters() if p.grad is not None]
    rng_snap = (
        random.getstate(),
        np.random.get_state()[1].copy(),
        torch.get_rng_state().clone(),
        [s.clone() for s in torch.cuda.get_rng_state_all()] if device.type == "cuda" else [],
    )
    return losses, params, grads, rng_snap


def test_collector_disabled_exact_zero_perturbation_and_rng() -> None:
    devices = [torch.device("cpu")]
    if torch.cuda.is_available():
        devices.append(torch.device("cuda:0"))
    for dev in devices:
        base_l, base_p, base_g, base_rng = _run_tiny_train_loop(dev, None)
        off_col = StepTelemetryCollector(StepTelemetryConfig(enabled=False), device=dev)
        off_l, off_p, off_g, off_rng = _run_tiny_train_loop(dev, off_col)
        assert off_col.collected_steps == 0
        assert off_col.host_sync_count == 0
        assert off_col.flush() == []
        for a, b in zip(base_l, off_l, strict=True):
            assert float((a - b).abs().max()) == 0.0
        for a, b in zip(base_p, off_p, strict=True):
            assert float((a - b).abs().max()) == 0.0
        for a, b in zip(base_g, off_g, strict=True):
            assert float((a - b).abs().max()) == 0.0
        assert base_rng[0] == off_rng[0]
        assert np.array_equal(base_rng[1], off_rng[1])
        assert torch.equal(base_rng[2], off_rng[2])
        for s1, s2 in zip(base_rng[3], off_rng[3], strict=True):
            assert torch.equal(s1, s2)


def test_collector_deferred_zero_host_sync_cpu_and_cuda(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    devices = [torch.device("cpu")]
    if torch.cuda.is_available():
        devices.append(torch.device("cuda:0"))

    for dev in devices:
        log_path = tmp_path / f"deferred_{dev.type}.jsonl"
        ledger = HashChainedTraceLedger(
            TraceLedgerConfig(
                run_id=f"def-{dev.type}",
                rung="rung1",
                mode="mode_a_dev",
                slot_id=0,
                max_parallel=2,
                path=log_path,
                allowed_root=tmp_path,
            )
        )
        col = StepTelemetryCollector(
            StepTelemetryConfig(
                enabled=True,
                collect_every=1,
                flush_every=8,
                slot_id=0,
                max_parallel=2,
                default_family="F2",
            ),
            ledger=ledger,
            device=dev,
        )
        mod = nn.Linear(16, 8, device=dev, dtype=torch.float32)
        orig_item = torch.Tensor.item
        item_calls = {"n": 0}

        def _forbid_item(self_t: torch.Tensor, _counter: dict[str, int] = item_calls):
            _counter["n"] += 1
            raise AssertionError("Forbidden per-step Tensor.item() host sync inside record_step!")

        try:
            ref_p_norm = math.sqrt(
                sum(float(p.detach().double().square().sum().cpu()) for p in mod.parameters())
            )
            for step in range(7):
                x = torch.ones(2, 16, device=dev, dtype=torch.float32) * (step + 1)
                mod.zero_grad(set_to_none=True)
                with col.phase_timer("fwd"):
                    loss = mod(x).square().mean()
                with col.phase_timer("bwd"):
                    loss.backward()
                monkeypatch.setattr(torch.Tensor, "item", _forbid_item)
                try:
                    res = col.record_step(
                        step=step,
                        module=mod,
                        tensor_scalars={"loss": loss.detach()},
                        fm8_bucket=17,
                        batch_samples=2,
                        world_steps=16,
                    )
                finally:
                    monkeypatch.setattr(torch.Tensor, "item", orig_item)
                assert res is None
                assert col.host_sync_count == 0
                assert col.flush_count == 0
            assert item_calls["n"] == 0
            assert col.pending_count == 7

            # Step 7 triggers the single batched flush for all 8 steps!
            out = col.record_step(step=7, module=mod, fm8_bucket=17, batch_samples=2)
            assert out is not None and len(out) == 8
            assert col.flush_count == 1
            assert col.host_sync_count == (1 if dev.type == "cuda" else 0)
            assert out[0]["metrics"]["param_l2_norm"] == pytest.approx(ref_p_norm, rel=1e-6)
            assert "fwd" in out[0]["step_ms_breakdown"]
            assert "bwd" in out[0]["step_ms_breakdown"]

            # Verify fp64_exact reduction mode achieves 1e-12 parity + exact zero_frac
            col_ex = StepTelemetryCollector(
                StepTelemetryConfig(flush_every=1, reduction_mode="fp64_exact"), device=dev
            )
            out_ex = col_ex.record_step(step=0, module=mod, fm8_bucket=17)
            assert out_ex is not None
            assert out_ex[0]["metrics"]["param_l2_norm"] == pytest.approx(ref_p_norm, rel=1e-12)
            assert "param_zero_frac" in out_ex[0]["metrics"]

            # Verify fp32_foreach catches single NaN element in grad via circuit breaker
            br_nan = AnomalyCircuitBreaker(CircuitBreakerConfig(strict_raise=False))
            col_nan = StepTelemetryCollector(
                StepTelemetryConfig(flush_every=1, reduction_mode="fp32_foreach"),
                breaker=br_nan,
                device=dev,
            )
            mod_nan = nn.Linear(4, 2, device=dev, dtype=torch.float32)
            mod_nan.weight.grad = torch.zeros_like(mod_nan.weight)
            mod_nan.weight.grad[0, 1] = float("nan")
            col_nan.record_step(step=0, module=mod_nan)
            assert br_nan.trigger_counts[TriggerCode.NAN_OR_INF.value] == 1

            # Test collect_every cadence
            col_cad = StepTelemetryCollector(
                StepTelemetryConfig(collect_every=3, flush_every=4), device=dev
            )
            for s in range(9):
                col_cad.record_step(step=s, host_scalars={"v": float(s)})
            assert col_cad.collected_steps == 3
            assert col_cad.skipped_steps == 6
            summary = col.summarize()
            assert summary.step_count == 8
            assert summary.family_counts == {"F2": 8}
        finally:
            ledger.close()

        ver = verify_trace_ledger(log_path, allowed_root=tmp_path)
        assert ver.ok is True and ver.entry_count == 8


# ---------------------------------------------------------------------------
# 7. All 9 Ultra-Granular Observers
# ---------------------------------------------------------------------------


def test_gradient_weight_and_single_zero_wakeup_observers() -> None:
    breaker = AnomalyCircuitBreaker(CircuitBreakerConfig(strict_raise=False))
    net = nn.Sequential(nn.Linear(4, 4), nn.Linear(4, 2))
    obs = GradientWeightObserver(
        default_family="F1",
        param_family_map={"0": "F1", "1": "F4"},
        grad_explosion_threshold=50.0,
        vanishing_grad_threshold=1e-8,
        vanishing_patience=2,
        breaker=breaker,
    )
    obs.snapshot_weights(net)
    x = torch.randn(3, 4)
    loss = net(x).sum()
    loss.backward()
    with torch.no_grad():
        for p in net.parameters():
            p.sub_(0.01 * p.grad)
    dead_act = torch.tensor([[1.0, 0.0, 2.0, 0.0], [0.5, 0.0, -1.0, 0.0]], dtype=torch.float32)
    rep = obs.observe(net, step=0, activations={"h": dead_act}, max_grad_norm=0.5)
    assert set(rep["per_family"].keys()) == {"F1", "F4"}
    assert rep["dead_activations"]["h"]["dead_unit_frac"] == pytest.approx(0.5)
    assert rep["global"]["was_clipped"] is True
    assert 0.0 < rep["global"]["clip_ratio"] < 1.0
    assert rep["per_family"]["F1"]["update_ratio"] > 0.0

    # Grad explosion & vanishing & NaN triggers
    net[0].weight.grad.fill_(100.0)
    obs.observe(net, step=1)
    assert breaker.trigger_counts[TriggerCode.GRAD_EXPLOSION.value] == 1

    for p in net.parameters():
        p.grad.zero_()
    obs.observe(net, step=2)
    obs.observe(net, step=3)
    assert breaker.trigger_counts[TriggerCode.SILENT_VANISHING.value] == 1

    net[0].weight.grad[0, 0] = float("nan")
    obs.observe(net, step=4)
    assert breaker.trigger_counts[TriggerCode.NAN_OR_INF.value] == 1

    # Single-Zero W_out=0 Wake-Up Monitor
    w_nonzero = nn.Parameter(torch.ones(2, 2, dtype=torch.float32))
    mon = SingleZeroWakeUpMonitor(max_silent_steps=3, breaker=breaker)
    with pytest.raises(ValueError, match="Single-Zero"):
        mon.register("bad", w_nonzero, family="F2")

    w_live = nn.Parameter(torch.zeros(2, 2, dtype=torch.float32))
    w_dead = nn.Parameter(torch.zeros(2, 2, dtype=torch.float32))
    mon.register("w_live", w_live, family="F1")
    mon.register("w_dead", w_dead, family="F5")

    w_live.grad = torch.full((2, 2), 0.1, dtype=torch.float32)
    w_dead.grad = torch.zeros(2, 2, dtype=torch.float32)
    r0 = mon.step(0)
    assert r0["adapters"]["w_live"]["first_nonzero_grad_step"] == 0
    assert r0["adapters"]["w_dead"]["double_zero_fm5_suspect"] is True
    with torch.no_grad():
        w_live.add_(0.01)
    mon.step(1)
    r2 = mon.step(2)
    assert r2["adapters"]["w_live"]["first_nonzero_weight_step"] == 1
    assert r2["adapters"]["w_live"]["alert"] is None
    assert r2["adapters"]["w_dead"]["alert"] == "silent_adapter_dead"
    assert len(mon.get_curve("w_live")) == 3
    assert any(a["code"] == "silent_adapter_dead" for a in r2["alerts"])


def test_symplectic_so2_moe_and_attention_observers() -> None:
    breaker = AnomalyCircuitBreaker(CircuitBreakerConfig(strict_raise=False))
    so2 = SymplecticSO2Observer(ortho_tol=1e-5, det_tol=1e-5, breaker=breaker)

    theta = torch.tensor([0.3, -1.2, 2.5], dtype=torch.float64)
    cs = torch.stack((torch.cos(theta), torch.sin(theta)), dim=-1)
    ok_res = so2.observe_phase_pairs(cs, step=0)
    assert ok_res["drift_alert"] is False
    assert ok_res["ortho_frob_max"] < 1e-14
    assert ok_res["det_drift_max"] < 1e-14

    # Perturbed rotation triggers SO2_DRIFT
    bad_q = torch.tensor([[1.05, 0.0], [0.0, 1.0]], dtype=torch.float32)
    bad_res = so2.observe_matrices(bad_q, step=1)
    assert bad_res["drift_alert"] is True
    assert breaker.trigger_counts[TriggerCode.SO2_DRIFT.value] == 1

    # Reflection (orthogonal with det=-1) triggers SO2_DRIFT
    refl = torch.tensor([[1.0, 0.0], [0.0, -1.0]], dtype=torch.float32)
    r_refl = so2.observe_matrices(refl, step=2)
    assert r_refl["reflection_count"] == 1 and r_refl["drift_alert"] is True

    # MoE Router Observer
    moe = MoERouterObserver(
        num_experts=4,
        min_expert_share=0.05,
        dead_expert_patience=2,
        dominance_threshold=0.80,
        breaker=breaker,
    )
    unif = torch.full((4, 4), 0.25, dtype=torch.float32)
    fm8 = [17, 17, 35, 52]
    regs = [
        MacroVolRegime.CALM_CONTANGO,
        MacroVolRegime.STRESS_BACKWARDATION,
        MacroVolRegime.CALM_CONTANGO,
        MacroVolRegime.LIQUIDITY_PANIC,
    ]
    r_u = moe.observe(step=0, probs=unif, fm8_partition_ids=fm8, regime_ids=regs)
    assert r_u["normalized_entropy"] == pytest.approx(1.0, abs=1e-12)
    assert r_u["load_balance_cv"] == pytest.approx(0.0, abs=1e-12)
    assert r_u["gini"] == pytest.approx(0.0, abs=1e-12)
    assert set(r_u["fm8_regime_crosstab"].keys()) == {"17", "35", "52"}
    assert r_u["dominance_alarm"] is False

    # Collapsed router: patience=2 -> trips on second step
    collapsed = torch.tensor([[0.97, 0.01, 0.01, 0.01]] * 4, dtype=torch.float32)
    moe.observe(step=1, probs=collapsed)
    assert breaker.trigger_counts[TriggerCode.MOE_DEAD_EXPERT.value] == 0
    r_c = moe.observe(step=2, probs=collapsed)
    assert r_c["dominance_alarm"] is True
    assert r_c["dead_experts"] == [1, 2, 3]
    assert breaker.trigger_counts[TriggerCode.MOE_DEAD_EXPERT.value] == 1

    # Attention stability: causal -inf allowed, +inf caught, head collapse measured
    attn = AttentionStabilityObserver(
        collapse_entropy_threshold=0.1,
        max_logit_alert=10.0,
        rmsnorm_max_scale=5.0,
        breaker=breaker,
    )
    logits = torch.zeros(1, 2, 4, 4, dtype=torch.float32)
    causal_mask = torch.triu(torch.ones(4, 4, dtype=torch.bool), diagonal=1)
    logits[..., causal_mask] = float("-inf")
    # Collapse head 1 to attend exclusively to key 0
    logits[0, 1, 1:, 0] = 50.0
    logits[0, 1, 1:, 1:] = torch.where(
        causal_mask[1:, 1:], torch.tensor(float("-inf")), torch.tensor(-50.0)
    )
    a_rep = attn.observe(
        step=0,
        pre_softmax_logits=logits,
        rmsnorm_scales={"ln_q": torch.tensor([1.0, 2.0, 6.0], dtype=torch.float32)},
    )
    assert a_rep["finite"] is True
    assert a_rep["max_pre_softmax_logit"] == pytest.approx(50.0)
    assert a_rep["logit_alert"] is True
    assert a_rep["head_collapse_ratio"] == pytest.approx(0.5)
    assert a_rep["rmsnorm_scales"]["ln_q"]["scale_alert"] is True

    bad_lg = torch.zeros(1, 1, 2, 2, dtype=torch.float32)
    bad_lg[0, 0, 0, 0] = float("inf")
    attn.observe(step=1, pre_softmax_logits=bad_lg)
    assert breaker.trigger_counts[TriggerCode.NAN_OR_INF.value] >= 1


def test_uncertainty_calibration_and_19q_crossings() -> None:
    breaker = AnomalyCircuitBreaker(CircuitBreakerConfig(strict_raise=False))
    obs = UncertaintyCalibrationObserver(alpha=0.10, conformal_window=4, breaker=breaker)

    q_ok = torch.linspace(-1.0, 1.0, 19, dtype=torch.float32).unsqueeze(0)
    r0 = obs.observe(
        step=0,
        killswitch_decision=_make_killswitch_decision(alert=RegimeAlertLevel.NORMAL),
        p_abstain=[0.1, 0.8, 0.2, 0.9],
        conformal_covered=[1, 1, 1, 0],
        conformal_label_avail_ts_ns=[SEAL_CUTOFF_TS_NS - 100] * 4,
        decision_ts_ns=SEAL_CUTOFF_TS_NS - 50,
        quantiles_19=q_ok,
        horizon_code="H_O2O",
        fm8_bucket=17,
    )
    assert r0["killswitch_trigger_rate"] == 0.0
    assert r0["step_abstention_rate"] == pytest.approx(0.5)
    assert r0["conformal_rolling_coverage"] == pytest.approx(0.75)
    assert r0["conformal_rolling_coverage_error"] == pytest.approx(0.15)
    assert r0["quantile_crossing_count"] == 0

    # Immature conformal label rejected (lookahead bias guard!)
    with pytest.raises(ValueError, match="CONFORMAL_LOOKAHEAD"):
        obs.observe(
            step=1,
            conformal_covered=[1],
            conformal_label_avail_ts_ns=[SEAL_CUTOFF_TS_NS - 10],
            decision_ts_ns=SEAL_CUTOFF_TS_NS - 50,
        )

    # Single 19-quantile crossing triggers QUANTILE_CROSSING
    q_cross = q_ok.clone()
    q_cross[0, 9], q_cross[0, 10] = q_cross[0, 10].item(), q_cross[0, 9].item()
    r1 = obs.observe(
        step=1,
        killswitch_decision=_make_killswitch_decision(
            alert=RegimeAlertLevel.STRUCTURAL_BREAK_ABSTAIN, gross_cap=0.0
        ),
        confidence_gate_eff=[0.0, 0.5, 0.8, 0.0],
        quantiles_19=q_cross,
        horizon_code="H_O2O",
    )
    assert r1["killswitch_trigger_rate"] == pytest.approx(0.5)
    assert r1["step_abstention_rate"] == pytest.approx(0.5)
    assert r1["quantile_crossing_count"] == 1
    assert r1["quantile_crossing_alert"] is True
    assert breaker.trigger_counts[TriggerCode.QUANTILE_CROSSING.value] == 1

    # Wrong quantile dimension rejected
    with pytest.raises(ValueError, match="19"):
        obs.observe(step=2, quantiles_19=torch.zeros(1, 17, dtype=torch.float32))


def test_data_source_quality_fm8_isolation_causality_and_mode_b_leak(tmp_path: Path) -> None:
    breaker = AnomalyCircuitBreaker(
        CircuitBreakerConfig(strict_raise=False, snapshot_dir=tmp_path, allowed_root=tmp_path)
    )
    obs = DataSourceQualityObserver(
        mode="mode_a_dev", snr_window=8, clip_z_threshold=3.0, breaker=breaker
    )
    base_ts = [SEAL_CUTOFF_TS_NS - (10 - i) * 86_400_000_000_000 for i in range(6)]
    pres = [
        PRESENCE_FRESH,
        PRESENCE_FRESH,
        PRESENCE_FRESH,
        PRESENCE_STALE_PIT,
        PRESENCE_ERA_ABSENT,
        PRESENCE_FRESH,
    ]
    vals_a = [1.0, 1.1, 0.9, 0.0, float("nan"), 1.05]  # NaN on ERA_ABSENT honestly ignored!
    r_us = obs.observe(
        step=0, source="ds_1926", fm8_bucket=17, presence=pres, timestamps_ns=base_ts, values=vals_a
    )
    assert r_us["step_fresh_share"] == pytest.approx(4 / 6)
    assert r_us["step_stale_pit_share"] == pytest.approx(1 / 6)
    assert r_us["step_era_absent_share"] == pytest.approx(1 / 6)
    assert r_us["causal_snr_db"] is not None

    # Mutate CN bucket (35) with huge extreme values -> US bucket (17) is bit-identical!
    us_before = obs.bucket_snapshot("ds_1926", 17)
    obs.observe(
        step=0,
        source="ds_1926",
        fm8_bucket=35,
        presence=[PRESENCE_FRESH] * 6,
        timestamps_ns=base_ts,
        values=[1e6, -1e6, 5e6, -5e6, 9e6, -9e6],
    )
    assert obs.bucket_snapshot("ds_1926", 17) == us_before

    # Strict causality: changing current observation x_t does NOT alter causal_snr_db at t!
    obs_c1 = DataSourceQualityObserver(mode="mode_a_dev", snr_window=8)
    obs_c2 = DataSourceQualityObserver(mode="mode_a_dev", snr_window=8)
    ts3 = base_ts[:4]
    p3 = [PRESENCE_FRESH] * 4
    c1 = obs_c1.observe(
        step=0,
        source="candles",
        fm8_bucket=52,
        presence=p3,
        timestamps_ns=ts3,
        values=[1.0, 1.2, 1.1, 0.5],
    )
    c2 = obs_c2.observe(
        step=0,
        source="candles",
        fm8_bucket=52,
        presence=p3,
        timestamps_ns=ts3,
        values=[1.0, 1.2, 1.1, 9999.0],
    )
    assert c1["causal_snr_db"] == c2["causal_snr_db"]
    assert c2["step_clip_count"] == 1

    # Active NaN trips NAN_OR_INF WITHOUT poisoning trailing causal window
    win_before = obs.bucket_snapshot("ds_1926", 17)["window_len"]
    nf_rep = obs.observe(
        step=1,
        source="ds_1926",
        fm8_bucket=17,
        presence=[PRESENCE_FRESH],
        timestamps_ns=[base_ts[-1]],
        values=[float("nan")],
    )
    assert nf_rep["finite"] is False
    assert obs.bucket_snapshot("ds_1926", 17)["window_len"] == win_before

    # Mode B leak in mode_a_dev ALWAYS fails closed (even when breaker strict_raise=False!)
    before_leak = obs.bucket_snapshot("b3_news", 17)
    with pytest.raises(ModeBLeakBreakerError) as exc_info:
        obs.observe(
            step=2,
            source="b3_news",
            fm8_bucket=17,
            presence=[PRESENCE_FRESH],
            timestamps_ns=["2024-01-01T00:00:00Z"],
            values=[0.1],
        )
    assert isinstance(exc_info.value, SealViolationError)
    assert exc_info.value.event.snapshot_path is not None
    ok_snap, err_snap, _ = verify_forensic_snapshot(
        exc_info.value.event.snapshot_path, allowed_root=tmp_path
    )
    assert ok_snap is True and err_snap is None
    assert obs.bucket_snapshot("b3_news", 17) == before_leak  # atomic zero mutation!

    # Mode B accepts >= 2024-01-01Z cleanly
    obs_b = DataSourceQualityObserver(mode="mode_b_sealed")
    rb = obs_b.observe(
        step=0,
        source="b9_hd",
        fm8_bucket=53,
        presence=[PRESENCE_FRESH],
        timestamps_ns=["2024-06-01T00:00:00Z"],
        values=[1.0],
    )
    assert rb["mode"] == "mode_b_sealed"

    # Invalid presence code rejected
    with pytest.raises(ValueError, match="INVALID_PRESENCE_CODE"):
        obs_b.observe(
            step=1,
            source="d9_1m",
            fm8_bucket=17,
            presence=[2],
            timestamps_ns=["2023-05-01T00:00:00Z"],
        )


def test_posttrain_rl_and_hardware_slot_observers() -> None:
    breaker = AnomalyCircuitBreaker(CircuitBreakerConfig(strict_raise=False))
    rl = PostTrainRLObserver(
        min_adv_std=1e-3,
        max_kl_vs_ref=0.5,
        calql_safety_tol=0.0,
        max_cagrad_dual_gap=1e-4,
        max_turnover=1.5,
        leverage_sat_threshold=0.99,
        leverage_sat_patience=2,
        breaker=breaker,
    )
    ok_r = rl.observe(
        RLStepMetrics(
            step=0,
            reward_terms={"utility": 1.0, "cvar": -0.2, "bridge": -0.05},
            adv_std=0.05,
            kl_vs_ref=0.02,
            ratio_clip_fraction=0.1,
            q_cal=torch.tensor([1.2, 0.5, 0.0], dtype=torch.float32),
            v_dfl=torch.tensor([1.0, 0.5, -0.1], dtype=torch.float32),
            cagrad_dual_gap=1e-6,
            prm_scores=[0.4, 0.6, 0.8],
            turnover=0.5,
            gross_leverage=0.995,  # streak=1 < patience=2
            action_std=0.1,
            policy_entropy=0.5,
            fm8_bucket=17,
        )
    )
    assert ok_r["total_reward"] == pytest.approx(0.75)
    assert ok_r["min_q_cal_minus_v_dfl"] == pytest.approx(0.0)
    assert ok_r["calql_safety_breach"] is False
    assert ok_r["reward_hack_sentinels"] == []

    # Cal-QL safety margin < 0 triggers CALQL_SAFETY_BREACH
    bad_q = rl.observe(
        RLStepMetrics(
            step=1,
            q_cal=torch.tensor([0.9, -0.001], dtype=torch.float32),
            v_dfl=torch.tensor([0.8, 0.0], dtype=torch.float32),
            gross_leverage=0.5,
        )
    )
    assert bad_q["calql_safety_breach"] is True
    assert breaker.trigger_counts[TriggerCode.CALQL_SAFETY_BREACH.value] == 1

    # Reward-hacking sentinels (turnover spike, exploit_b_hit, zero diversity, abstain bonus)
    hack = rl.observe(
        RLStepMetrics(
            step=2,
            adv_std=1e-6,
            turnover=3.0,
            abstain_bonus=0.01,
            exploit_b_hit=True,
        )
    )
    assert len(hack["reward_hack_sentinels"]) == 4
    assert breaker.trigger_counts[TriggerCode.REWARD_HACK_SENTINEL.value] == 1

    # Hardware slot monitor
    hw = HardwareSlotMonitor(slot_id=1, max_parallel=2, slot_vram_cap_gib=42.0)
    snap = hw.snapshot(
        step=5,
        step_ms_breakdown={"data": 1.0, "fwd": 4.0, "bwd": 6.0, "opt": 1.0, "telemetry": 0.2},
        batch_samples=122,
        world_steps=1220,
    )
    assert snap["slot_id"] == 1 and snap["max_parallel"] == 2
    assert snap["cpu_rss_bytes"] > 0
    assert snap["step_ms_breakdown"]["total"] == pytest.approx(12.2)
    assert snap["samples_per_sec"] == pytest.approx(10000.0, rel=1e-6)
    assert snap["world_steps_per_sec"] == pytest.approx(100000.0, rel=1e-6)
    with pytest.raises(ValueError, match="Unknown timing phase"):
        hw.snapshot(step=6, step_ms_breakdown={"bogus": 1.0})


# ---------------------------------------------------------------------------
# 8. Circuit-Breaker Forensic Snapshots (ALL 10 Trigger Codes) & Aggregator
# ---------------------------------------------------------------------------


def test_circuit_breaker_all_10_codes_forensic_snapshots_and_aggregator(tmp_path: Path) -> None:
    log_path = tmp_path / "cb.jsonl"
    snap_dir = tmp_path / "snaps"
    clock = _make_fixed_clock()
    ledger = HashChainedTraceLedger(
        TraceLedgerConfig(
            run_id="cb-run",
            rung="rung3",
            mode="mode_a_dev",
            slot_id=0,
            max_parallel=2,
            path=log_path,
            allowed_root=tmp_path,
            deterministic_clock=clock,
        )
    )
    ledger.append(
        "step_telemetry", {"step": 0, "family": "F1", "slot_id": 0, "metrics": {"loss": 1.5}}
    )
    mod = nn.Linear(4, 2, dtype=torch.float32)
    mod(torch.ones(1, 4)).sum().backward()

    breaker = AnomalyCircuitBreaker(
        CircuitBreakerConfig(
            strict_raise=False,
            snapshot_dir=snap_dir,
            allowed_root=tmp_path,
            run_id="cb-run",
            rung="rung3",
            mode="mode_a_dev",
            slot_id=0,
            max_parallel=2,
            seed=42,
            deterministic_clock=clock,
        ),
        ledger=ledger,
    )
    try:
        for idx, code in enumerate(TriggerCode):
            ev = breaker.trip(
                trigger_code=code,
                offending_module=f"mod_{idx}",
                step=idx + 1,
                reason=f"synthetic {code.value}",
                family=CANONICAL_FIVE_FAMILIES[idx % 5],
                fm8_bucket=17,
                metrics={
                    "bad_float": float("nan"),
                    "inf_float": float("inf"),
                    "api_key": "top-secret-key",
                },
                module=mod,
            )
            assert ev.snapshot_path is not None
            ok, err, loaded = verify_forensic_snapshot(ev.snapshot_path, allowed_root=tmp_path)
            assert ok is True and err is None and loaded is not None
            assert loaded["trigger_code"] == code.value
            assert loaded["seed"] == 42
            assert loaded["param_grad_digest"]["present"] is True
            assert loaded["precision_policy_1934"]["compliant"] is True
            assert loaded["metrics"]["api_key"] == REDACTED_SENTINEL
            # Verify NO double-escaping of IEEE_TAG_NAN on disk!
            assert loaded["metrics"]["bad_float"] == IEEE_TAG_NAN
            assert loaded["metrics"]["inf_float"] == IEEE_TAG_POS_INF
            assert len(loaded["recent_ring_summaries"]) >= 1

        # strict_raise=True raises CircuitBreakerTrippedError
        with pytest.raises(CircuitBreakerTrippedError):
            breaker.trip(
                trigger_code=TriggerCode.GRAD_EXPLOSION,
                offending_module="head",
                step=99,
                reason="boom",
                strict_raise=True,
            )

        # Single-byte tamper in saved forensic snapshot detected
        first_snap = Path(breaker.events[0].snapshot_path)  # type: ignore[arg-type]
        raw_s = first_snap.read_bytes()
        first_snap.write_bytes(raw_s.replace(b'"seed":42', b'"seed":43'))
        ok_bad, err_bad, _ = verify_forensic_snapshot(first_snap, allowed_root=tmp_path)
        assert ok_bad is False and err_bad == "SNAPSHOT_SHA256_MISMATCH"
    finally:
        ledger.close()

    # Summary aggregator verifies & summarizes JSONL deterministically
    s1 = TraceSummaryAggregator.from_jsonl(log_path, allowed_root=tmp_path)
    s2 = TraceSummaryAggregator.from_jsonl(log_path, allowed_root=tmp_path)
    assert s1.summary_sha256 == s2.summary_sha256
    assert s1.entry_count == 12
    assert s1.step_count == 1
    assert s1.trigger_counts[TriggerCode.GRAD_EXPLOSION.value] == 2
    assert s1.verified is True

    # Tampering ledger causes from_jsonl(verify=True) to fail closed
    log_path.write_bytes(log_path.read_bytes()[:-1])
    with pytest.raises(ValueError, match="verification failed"):
        TraceSummaryAggregator.from_jsonl(log_path, allowed_root=tmp_path, verify=True)


def test_adversarial_uint64_fp16_evilstr_masked_moe_and_pre1970(tmp_path: Path) -> None:
    class EvilStr(str):
        """Hostile str subclass used to verify exact-type guards."""

    # uint64 wraparound rejected fail-closed (never wraps into negative pre-1970 Mode A ts!)
    obs_ds = DataSourceQualityObserver(mode="mode_a_dev")
    with pytest.raises(ValueError):
        obs_ds.observe(
            step=0,
            source="ds_1926",
            fm8_bucket=17,
            presence=[PRESENCE_FRESH],
            timestamps_ns=np.array([2**64 - 10**18], dtype=np.uint64),
            values=[1.0],
        )

    # Pre-1970 (1929-10-29) and exact epoch ts == 0 (1970-01-01T00:00:00Z) accepted in mode_a_dev
    r_hist = obs_ds.observe(
        step=0,
        source="ds_1926",
        fm8_bucket=18,
        presence=[PRESENCE_FRESH, PRESENCE_FRESH],
        timestamps_ns=["1929-10-29T00:00:00Z", 0],
        values=[0.5, 0.7],
    )
    assert r_hist["max_ts_ns"] == 0

    # np.float16 rejected everywhere under #1934
    with pytest.raises(PrecisionBreach1934Error):
        OnlineWelfordFP64().update(np.float16(1.0))
    with pytest.raises(PrecisionBreach1934Error):
        OnlineWelfordFP64().update_batch(np.array([1.0, 2.0], dtype=np.float16))
    with pytest.raises(PrecisionBreach1934Error):
        UncertaintyCalibrationObserver().observe(
            step=0, quantiles_19=np.linspace(-1, 1, 19, dtype=np.float16)
        )
    with pytest.raises(PrecisionBreach1934Error):
        obs_ds.observe(
            step=1,
            source="ds_2000",
            fm8_bucket=17,
            presence=[PRESENCE_FRESH],
            timestamps_ns=[0],
            values=np.array([1.0], dtype=np.float16),
        )
    with pytest.raises(PrecisionBreach1934Error):
        PostTrainRLObserver().observe(
            RLStepMetrics(
                step=0,
                q_cal=np.array([1.0], dtype=np.float16),
                v_dfl=np.array([0.5], dtype=np.float32),
            )
        )
    with pytest.raises(PrecisionBreach1934Error):
        GradientWeightObserver().observe(
            nn.Linear(2, 2),
            step=0,
            max_grad_norm=1.0,
            pre_clip_grad_norm=np.float16(2.0),  # type: ignore[arg-type]
        )

    # complex32 buffer rejected under #1934
    chalf = getattr(torch, "complex32", None)
    if chalf is not None:
        m_c = nn.Linear(2, 2, dtype=torch.float32)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            c32_buf = torch.zeros(2, dtype=chalf)
        m_c.register_buffer("c32", c32_buf)
        with pytest.raises(PrecisionBreach1934Error, match="buffer"):
            assert_module_params_fp32(m_c)

    # EvilStr rejected as JSON key & canonical data source, redacted as value
    with pytest.raises(TypeError, match="exact str"):
        canonical_json_dumps({EvilStr("k"): 1})
    with pytest.raises(ValueError, match="INVALID_DATA_SOURCE"):
        validate_data_source(EvilStr("ds_1926"))
    assert redact_secrets({"note": EvilStr("ghp_123456789012345678901234567890")})["note"] == (
        REDACTED_SENTINEL
    )

    # MoERouterObserver allows zero-sum masked rows while rejecting illegal masked FM-8 codes
    moe = MoERouterObserver(num_experts=2)
    probs = torch.tensor([[0.5, 0.5], [0.0, 0.0]], dtype=torch.float32)
    mask = torch.tensor([True, False], dtype=torch.bool)
    r_m = moe.observe(step=0, probs=probs, valid_mask=mask, fm8_partition_ids=[17, -1])
    assert r_m["active_tokens"] == 1
    with pytest.raises(ValueError, match="ILLEGAL_FM8"):
        moe.observe(step=1, probs=probs, valid_mask=mask, fm8_partition_ids=[17, 999])

    # Empty SO(2) batch rejected cleanly
    with pytest.raises(ValueError, match="Empty matrix batch"):
        SymplecticSO2Observer().observe_matrices(torch.empty(0, 2, 2, dtype=torch.float32), step=0)

    # Breaker logs NaN without double-escaping to tag ledger AND cleanly to strict reject ledger
    for mode_nf in ("tag", "reject"):
        p = tmp_path / f"cb_{mode_nf}.jsonl"
        with HashChainedTraceLedger(
            TraceLedgerConfig(
                run_id=f"nf-{mode_nf}",
                path=p,
                allowed_root=tmp_path,
                nonfinite_mode=mode_nf,  # type: ignore[arg-type]
            )
        ) as led:
            br = AnomalyCircuitBreaker(CircuitBreakerConfig(strict_raise=False), ledger=led)
            br.trip(
                trigger_code=TriggerCode.NAN_OR_INF,
                offending_module="head",
                step=1,
                reason="nan test",
                metrics={"x": float("nan")},
            )
            assert led.ring_snapshot(1)[0]["payload"]["metrics"]["x"] == IEEE_TAG_NAN
        assert verify_trace_ledger(p, allowed_root=tmp_path).ok is True

    # Mixed Python list [np.float16, float] rejected BEFORE numpy float64 promotion (#1934)
    with pytest.raises(PrecisionBreach1934Error):
        obs_ds.observe(
            step=2,
            source="ds_2000",
            fm8_bucket=17,
            presence=[PRESENCE_FRESH, PRESENCE_FRESH],
            timestamps_ns=[0, 1],
            values=[np.float16(1.0), 2.0],  # type: ignore[list-item]
        )
    with pytest.raises(PrecisionBreach1934Error):
        PostTrainRLObserver().observe(
            RLStepMetrics(step=0, q_cal=[np.float16(1.0), 2.0], v_dfl=[0.5, 0.5])  # type: ignore[list-item]
        )

    # Direct StrictFP32AutogradGuard.backward(ctx, bf16) fails closed
    class _DummyCtx:
        module_ref = None
        allow_fp64 = False
        check_cudnn_tf32 = True

    with pytest.raises(PrecisionBreach1934Error):
        StrictFP32AutogradGuard.backward(_DummyCtx(), torch.ones(2, dtype=torch.bfloat16))

    # Collector with module=None + tensor_scalars still enforces #1934 under autocast
    col = StepTelemetryCollector(StepTelemetryConfig(enabled=True, flush_every=4))
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        with pytest.raises(PrecisionBreach1934Error):
            col.record_step(step=0, tensor_scalars={"loss": torch.tensor(1.0, dtype=torch.float32)})


# ---------------------------------------------------------------------------
# 9. Pass-2 Adversarial Remediation Regression Tests (ALL 23 Pass-1 Findings)
# ---------------------------------------------------------------------------


def test_p0_1_multistream_cuda_dma_no_stale_read_and_single_stream_one_sync() -> None:
    """[P0-1] Multi-stream CUDA flush waits for every stream; single-stream stays 1 sync."""
    devices = [torch.device("cpu")]
    if torch.cuda.is_available():
        devices.append(torch.device("cuda:0"))
    for dev in devices:
        col = StepTelemetryCollector(
            StepTelemetryConfig(
                enabled=True,
                flush_every=8,
                use_pinned_staging=(dev.type == "cuda"),
                include_hardware_on_flush=False,
            ),
            device=dev,
        )
        if dev.type == "cuda":
            # Pre-allocate & poison pinned staging pool so any stale DMA read is caught immediately
            for _ in range(9):
                buf = col._acquire_staging_slot(1, pinned=True)
                buf.fill_(-999999.0)
            col._staging_cursor[1] = 0

            s1 = torch.cuda.Stream(device=dev)
            s2 = torch.cuda.Stream(device=dev)
            t_s1 = torch.tensor(123.456, device=dev, dtype=torch.float32)
            t_s2 = torch.tensor(7.25, device=dev, dtype=torch.float32)
            with torch.cuda.stream(s1):
                torch.cuda._sleep(80_000_000)
                v1 = t_s1 + 2.0
                col.record_step(step=0, tensor_scalars={"val": v1})
            with torch.cuda.stream(s2):
                col.record_step(step=1, tensor_scalars={"val": t_s2})
            fl = col.flush()
            assert len(fl) == 2
            assert fl[0]["metrics"]["val"] == pytest.approx(125.456, rel=1e-6)
            assert fl[1]["metrics"]["val"] == pytest.approx(7.25, rel=1e-6)

            # Single-stream regression: 4 staged steps flush with EXACTLY 1 host sync
            col_ss = StepTelemetryCollector(
                StepTelemetryConfig(
                    enabled=True,
                    flush_every=8,
                    use_pinned_staging=True,
                    include_hardware_on_flush=False,
                ),
                device=dev,
            )
            for st_i in range(4):
                col_ss.record_step(
                    step=st_i,
                    tensor_scalars={"v": torch.tensor(float(st_i + 1), device=dev)},
                )
            assert col_ss.host_sync_count == 0
            fl_ss = col_ss.flush()
            assert len(fl_ss) == 4
            assert col_ss.host_sync_count == 1
        else:
            for st_i in range(3):
                col.record_step(step=st_i, tensor_scalars={"v": torch.tensor(float(st_i))})
            fl_cpu = col.flush()
            assert [r["metrics"]["v"] for r in fl_cpu] == [0.0, 1.0, 2.0]


def test_p0_2_fp32_foreach_overflow_and_subnormal_safe_no_false_nan(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """[P0-2] & [P2-7e] Default fp32_foreach avoids overflow/underflow & emits *_all_finite."""
    devices = [torch.device("cpu")]
    if torch.cuda.is_available():
        devices.append(torch.device("cuda:0"))
    cases = [
        (4, 1e19, 2e19),
        (1_000_000, 2e16, 2e19),
        (4, 2e38, 4e38),
        (4, float(np.float32(1.4012985e-45)), 2.0 * float(np.float32(1.4012985e-45))),
        (4, 0.0, 0.0),
    ]
    for dev in devices:
        for n_el, mag, expected_norm in cases:
            m = nn.Module()
            m.w = nn.Parameter(torch.full((n_el,), mag, device=dev, dtype=torch.float32))
            m.w.grad = torch.full((n_el,), mag, device=dev, dtype=torch.float32)
            brk = AnomalyCircuitBreaker(CircuitBreakerConfig(strict_raise=True))
            col = StepTelemetryCollector(
                StepTelemetryConfig(
                    enabled=True,
                    flush_every=4,
                    reduction_mode="fp32_foreach",
                    grad_explosion_threshold=1e300,
                    include_hardware_on_flush=False,
                ),
                breaker=brk,
                device=dev,
            )

            orig_item = torch.Tensor.item

            def _forbid_item(self: torch.Tensor) -> object:
                raise AssertionError("Tensor.item() must not be called during record_step()")

            monkeypatch.setattr(torch.Tensor, "item", _forbid_item)
            try:
                col.record_step(step=0, module=m)
            finally:
                monkeypatch.setattr(torch.Tensor, "item", orig_item)

            fl = col.flush()
            assert brk.tripped is False
            met = fl[0]["metrics"]
            assert met["param_all_finite"] == 1.0
            assert met["grad_all_finite"] == 1.0
            assert "param_finite_frac" not in met
            assert "grad_finite_frac" not in met
            if expected_norm == 0.0:
                assert met["param_l2_norm"] == 0.0
                assert met["grad_l2_norm"] == 0.0
            else:
                assert met["param_l2_norm"] == pytest.approx(expected_norm, rel=1e-5)
                assert met["grad_l2_norm"] == pytest.approx(expected_norm, rel=1e-5)

        # True NaN and +inf MUST still fire NAN_OR_INF with param_all_finite == 0.0
        for bad_val in (math.nan, math.inf, -math.inf):
            m_bad = nn.Module()
            m_bad.w = nn.Parameter(
                torch.tensor([1.0, bad_val, 2.0, 3.0], device=dev, dtype=torch.float32)
            )
            brk_bad = AnomalyCircuitBreaker(CircuitBreakerConfig(strict_raise=False))
            col_bad = StepTelemetryCollector(
                StepTelemetryConfig(
                    enabled=True,
                    flush_every=2,
                    reduction_mode="fp32_foreach",
                    include_hardware_on_flush=False,
                ),
                breaker=brk_bad,
                device=dev,
            )
            col_bad.record_step(step=0, module=m_bad)
            fl_bad = col_bad.flush()
            assert fl_bad[0]["metrics"]["param_all_finite"] == 0.0
            assert brk_bad.trigger_counts[TriggerCode.NAN_OR_INF.value] == 1


def test_p0_3_pytorch214_fp32_precision_mixed_api_and_import_safety(tmp_path: Path) -> None:
    """[P0-3] New PyTorch 2.14 fp32_precision knobs never crash import, guard, enforce, or trip."""
    repo_root = Path(__file__).resolve().parents[2]
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH",)}
    env["PYTHONPATH"] = str(repo_root / "src")
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"

    script = r"""
import tempfile
from pathlib import Path
import torch

# 1. Mutate mkldnn.fp32_precision BEFORE importing v15_observability_traces
if hasattr(torch.backends, "mkldnn") and hasattr(torch.backends.mkldnn, "fp32_precision"):
    torch.backends.mkldnn.fp32_precision = "bf16"

from mars_titan.v15.tier_b import v15_observability_traces as mod

# Import must succeed; guard must raise PrecisionBreach1934Error (NOT plain RuntimeError)
if hasattr(torch.backends, "mkldnn") and hasattr(torch.backends.mkldnn, "fp32_precision"):
    try:
        mod.assert_strict_ieee_fp32_runtime()
        raise AssertionError("Expected PrecisionBreach1934Error for pre-import mkldnn=bf16")
    except mod.PrecisionBreach1934Error:
        pass

mod.enforce_strict_ieee_fp32()
mod.assert_strict_ieee_fp32_runtime()

with tempfile.TemporaryDirectory() as td:
    td_p = Path(td)
    brk = mod.AnomalyCircuitBreaker(
        mod.CircuitBreakerConfig(
            strict_raise=False, snapshot_dir=td_p, allowed_root=td_p
        )
    )
    # 2. Test each new fp32_precision knob AFTER import + breaker.trip() survival
    mutations = [
        (getattr(torch.backends, "mkldnn", None), "bf16"),
        (getattr(getattr(torch.backends, "cuda", None), "matmul", None), "tf32"),
        (torch.backends, "tf32"),
        (getattr(getattr(torch.backends, "cudnn", None), "conv", None), "tf32"),
    ]
    for idx, (obj, val) in enumerate(mutations):
        if obj is None or not hasattr(obj, "fp32_precision"):
            continue
        obj.fp32_precision = val
        try:
            mod.assert_strict_ieee_fp32_runtime()
            raise AssertionError(f"Expected PrecisionBreach1934Error for mutation {idx}")
        except mod.PrecisionBreach1934Error as exc:
            ev = brk.trip(
                trigger_code=mod.TriggerCode.PRECISION_BREACH_1934,
                offending_module=f"knob_{idx}",
                step=idx,
                reason=str(exc),
            )
            assert ev.snapshot_path is not None
            ok, reason, _ = mod.verify_forensic_snapshot(ev.snapshot_path, allowed_root=td_p)
            assert ok, f"Snapshot invalid: {reason}"
        mod.enforce_strict_ieee_fp32()
        pol = mod.snapshot_precision_policy_1934()
        assert pol["compliant"] is True, f"Left violations after enforce: {pol}"
print("SUBPROC_FP32_PREC_OK")
"""
    proc = subprocess.run(
        [sys.executable, "-W", "error", "-c", script],
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    assert "SUBPROC_FP32_PREC_OK" in proc.stdout


def test_p0_4_fp8_fp4_forensic_digest_and_breaker_no_crash(tmp_path: Path) -> None:
    """[P0-4] float8_e4m3fn & float4_e2m1fn_x2 never crash compute_param_grad_digest or breaker."""
    exotic_names = ("float8_e4m3fn", "float8_e5m2", "float4_e2m1fn_x2")
    tested = 0
    for dname in exotic_names:
        dt_obj = getattr(torch, dname, None)
        if dt_obj is None:
            continue
        tested += 1
        m = nn.Module()
        # Allocate via uint8.view(dt_obj): safe under use_deterministic_algorithms(True)
        # (PyTorch 2.14 lacks fill_empty_deterministic_ for Float4_e2m1fn_x2).
        raw_p = torch.zeros((4 * dt_obj.itemsize,), dtype=torch.uint8).view(dt_obj)
        m.p = nn.Parameter(raw_p, requires_grad=False)
        dig = compute_param_grad_digest(m)
        assert dig["present"] is True
        assert any(dname in v for v in dig["dtype_violations"])

        brk_strict = AnomalyCircuitBreaker(
            CircuitBreakerConfig(strict_raise=True, snapshot_dir=tmp_path, allowed_root=tmp_path)
        )
        gobs = GradientWeightObserver(breaker=brk_strict)
        with pytest.raises(PrecisionBreachBreakerError):
            gobs.observe(m, step=0)

        col_strict = StepTelemetryCollector(
            StepTelemetryConfig(enabled=True, flush_every=2),
            breaker=brk_strict,
        )
        with pytest.raises(PrecisionBreachBreakerError):
            col_strict.record_step(step=0, module=m)

        # Also strict_raise=False returns cleanly without crashing downstream kernels
        brk_soft = AnomalyCircuitBreaker(CircuitBreakerConfig(strict_raise=False))
        rep = GradientWeightObserver(breaker=brk_soft).observe(m, step=1)
        assert rep["precision_breach_1934"] is True
        assert (
            StepTelemetryCollector(
                StepTelemetryConfig(enabled=True, flush_every=2), breaker=brk_soft
            ).record_step(step=1, module=m)
            is None
        )
        assert brk_soft.trigger_counts[TriggerCode.PRECISION_BREACH_1934.value] == 2
    assert tested >= 1


def test_p0_5_all_1934_guard_bypasses_closed() -> None:
    """[P0-5] Buffers, hooks (complex & kwargs), 0-param collector, masks & nested seqs blocked."""
    # 1. Buffer allowlist: reject float4, bcomplex32, complex64, complex128; accept float32/64/int64
    for dname in ("float4_e2m1fn_x2", "bcomplex32", "complex32", "complex64", "complex128"):
        dt_obj = getattr(torch, dname, None)
        if dt_obj is None:
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            buf = torch.zeros((2 * dt_obj.itemsize,), dtype=torch.uint8).view(dt_obj)
        m = nn.Module()
        m.register_buffer("bad", buf)
        with pytest.raises(PrecisionBreach1934Error):
            assert_module_params_fp32(m)

    m_ok = nn.Module()
    m_ok.register_buffer("f32", torch.zeros(2, dtype=torch.float32))
    m_ok.register_buffer("f64", torch.zeros(2, dtype=torch.float64))
    m_ok.register_buffer("i64", torch.zeros(2, dtype=torch.int64))
    assert_module_params_fp32(m_ok)

    # 2. Hooks: reject complex inputs AND bfloat16 kwargs
    class _KwMod(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x

    kw_m = _KwMod()
    with attach_fp32_module_hooks(kw_m):
        with pytest.raises(PrecisionBreach1934Error):
            kw_m(x=torch.ones(2, dtype=torch.bfloat16))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            c_in = torch.ones(2, dtype=torch.complex32)
        with pytest.raises(PrecisionBreach1934Error):
            kw_m(c_in)
        with pytest.raises(PrecisionBreach1934Error):
            kw_m(torch.ones(2, dtype=torch.complex64))

    # 3. StepTelemetryCollector: 0-param module w/ bf16 buffer, nn.ReLU under autocast,
    #    host_scalars-only autocast, host_scalars np.float16 / nested list, tensor_scalars complex
    col = StepTelemetryCollector(StepTelemetryConfig(enabled=True, flush_every=4))
    m_bf_buf = nn.Module()
    m_bf_buf.register_buffer("bf", torch.ones(2, dtype=torch.bfloat16))
    with pytest.raises(PrecisionBreach1934Error):
        col.record_step(step=0, module=m_bf_buf)

    relu = nn.ReLU()
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        with pytest.raises(PrecisionBreach1934Error):
            col.record_step(step=0, module=relu)
        with pytest.raises(PrecisionBreach1934Error):
            col.record_step(step=0, host_scalars={"loss": 1.0})

    with pytest.raises(PrecisionBreach1934Error):
        col.record_step(step=0, host_scalars={"loss": np.float16(1.0)})  # type: ignore[dict-item]
    with pytest.raises(PrecisionBreach1934Error):
        col.record_step(step=0, host_scalars={"z": 1 + 2j})  # type: ignore[dict-item]
    with pytest.raises(PrecisionBreach1934Error):
        col.record_step(
            step=0,
            host_scalars={"arr": [np.float16(1.0)]},  # type: ignore[dict-item]
        )
    with pytest.raises(PrecisionBreach1934Error):
        col.record_step(step=0, tensor_scalars={"z": torch.tensor(1 + 2j, dtype=torch.complex64)})

    # 4. Nested list of ndarray float16 & deque of np.float16 in DataSourceQualityObserver
    dso = DataSourceQualityObserver(mode=TraceMode.MODE_A_DEV)
    ts2 = [1_600_000_000_000_000_000, 1_600_000_060_000_000_000]
    with pytest.raises(PrecisionBreach1934Error):
        dso.observe(
            step=0,
            source="candles",
            fm8_bucket=17,
            presence=[1, 1],
            timestamps_ns=ts2,
            values=[np.array(1.0, dtype=np.float16), np.array(2.0, dtype=np.float32)],  # type: ignore[list-item]
        )
    with pytest.raises(PrecisionBreach1934Error):
        dso.observe(
            step=0,
            source="candles",
            fm8_bucket=17,
            presence=[1, 1],
            timestamps_ns=ts2,
            values=deque([np.float16(1.0), 2.0]),  # type: ignore[arg-type]
        )

    # 5. AttentionStabilityObserver bf16 & fp8 attn_mask rejected
    aobs = AttentionStabilityObserver()
    lg = torch.zeros(1, 2, 3, 3, dtype=torch.float32)
    with pytest.raises(PrecisionBreach1934Error):
        aobs.observe(
            step=0, pre_softmax_logits=lg, attn_mask=torch.zeros(1, 2, 3, 3, dtype=torch.bfloat16)
        )
    fp8 = getattr(torch, "float8_e4m3fn", None)
    if fp8 is not None:
        with pytest.raises(PrecisionBreach1934Error):
            aobs.observe(
                step=0, pre_softmax_logits=lg, attn_mask=torch.zeros(1, 2, 3, 3, dtype=fp8)
            )

    # 6. UncertaintyCalibrationObserver complex64 p_abstain rejected (zero UserWarning!)
    uobs = UncertaintyCalibrationObserver()
    with pytest.raises(PrecisionBreach1934Error):
        uobs.observe(step=0, p_abstain=torch.tensor([0.2 + 0.1j], dtype=torch.complex64))

    # 7. NeumaierAccumulatorFP64.add & canonical_json_dumps reject np.float16 / bf16 / complex
    acc = NeumaierAccumulatorFP64()
    with pytest.raises(PrecisionBreach1934Error):
        acc.add(np.float16(1.5))  # type: ignore[arg-type]
    with pytest.raises(PrecisionBreach1934Error):
        acc.add(1 + 2j)  # type: ignore[arg-type]
    with pytest.raises(PrecisionBreach1934Error):
        canonical_json_dumps({"x": np.float16(1.5)})
    with pytest.raises(PrecisionBreach1934Error):
        canonical_json_dumps({"x": torch.ones(2, dtype=torch.bfloat16)})
    with pytest.raises(PrecisionBreach1934Error):
        canonical_json_dumps({"x": 1 + 2j})

    # Breaker.trip() still handles accidental sub-FP32 diagnostic metric without crashing
    brk = AnomalyCircuitBreaker(CircuitBreakerConfig(strict_raise=False))
    ev = brk.trip(
        trigger_code=TriggerCode.PRECISION_BREACH_1934,
        offending_module="diag_mod",
        step=0,
        reason="bf16 diagnostic",
        metrics={"bad_t": torch.ones(2, dtype=torch.bfloat16), "bad_f16": np.float16(1.5)},
    )
    assert "bfloat16" in str(ev.snapshot["metrics"]["bad_t"])
    assert "float16" in str(ev.snapshot["metrics"]["bad_f16"])


def test_p0_6_secret_redaction_camelcase_plural_urls_basic_and_key_spoofing() -> None:
    """[P0-6] All 14 camelCase/plural keys, URLs, Basic/inline creds, & EvilStr keys blocked."""
    secret_keys = [
        "accessToken",
        "authToken",
        "refreshToken",
        "idToken",
        "sessionToken",
        "oauthToken",
        "jwtToken",
        "csrfToken",
        "dbPwd",
        "userAuth",
        "userPassphrase",
        "access_tokens",
        "refresh_tokens",
        "session_tokens",
    ]
    payload = {k: f"PLAIN_{k}_9999" for k in secret_keys}
    # ML token counters must remain intact
    safe_ml = {
        "n_tokens": 256,
        "active_tokens": 128,
        "token_count": 512,
        "tokens_per_sec": 1200.5,
        "num_tokens": 64,
    }
    red = redact_secrets({**payload, **safe_ml})
    for k in secret_keys:
        assert red[k] == REDACTED_SENTINEL, f"Secret key not redacted: {k}"
    for k, v in safe_ml.items():
        assert red[k] == v, f"Benign ML counter wrongly redacted: {k}"

    secret_strings = {
        "url_https": "https://admin:SuperSecretPass99@api.example.com/v1/trades",
        "url_pg": "postgresql://postgres:my_db_pass_123@db.internal:5432/prod",
        "url_redis": "redis://:redis_secret_tok@cache.local:6379/0",
        "exc_kw": "RuntimeError: auth failed with api_key=abc1234567890 password=hunter2",
        "exc_basic": "HTTPError: Authorization: Basic dXNlcjpwYXNzd29yZDEyMw==",
    }
    red_s = redact_secrets(secret_strings)
    for k, orig in secret_strings.items():
        assert red_s[k] == REDACTED_SENTINEL, f"Secret value not redacted: {k} -> {orig}"

    # Non-secret strings must remain untouched
    benign = {
        "url_clean": "https://api.example.com/v1/trades",
        "log": "step=10 loss=0.42 n_tokens=128",
        "note": "basic sanity check passed",
    }
    assert redact_secrets(benign) == benign

    # Colliding non-str keys & str-subclass spoofing __str__ rejected
    with pytest.raises(TypeError):
        canonical_json_dumps({1: "first", "1": "second"}, redact=True)

    class _DisguisedKey(str):
        def __str__(self) -> str:
            return "n_tokens"

    with pytest.raises(TypeError):
        canonical_json_dumps({_DisguisedKey("api_key"): "MY_LIVE_SECRET"}, redact=True)
    # Even under strict_keys=False, real str.__str__ is used so api_key is still redacted!
    non_strict = redact_secrets({_DisguisedKey("api_key"): "MY_LIVE_SECRET"}, strict_keys=False)
    assert non_strict["api_key"] == REDACTED_SENTINEL
    assert "MY_LIVE_SECRET" not in str(non_strict)


def test_p1_1_ancestor_symlink_hardlink_del_and_single_open_from_jsonl(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """[P1-1] Reject symlink ancestors of allowed_root, hardlinks, DEL 0x7f, and double-open."""
    real_dir = tmp_path / "real"
    (real_dir / "sub").mkdir(parents=True)
    sym_parent = tmp_path / "sym_parent"
    sym_parent.symlink_to(real_dir)
    with pytest.raises(PathSecurityError):
        validate_safe_path(
            sym_parent / "sub" / "trace.jsonl",
            allowed_root=sym_parent / "sub",
            allow_directory=False,
        )

    # Hardlink refused without truncating original target
    orig = real_dir / "orig.txt"
    orig.write_bytes(b"DO_NOT_TRUNCATE")
    link = real_dir / "link.jsonl"
    os.link(orig, link)
    with pytest.raises(PathSecurityError):
        validate_safe_path(link, allowed_root=real_dir, allow_directory=False)
    with pytest.raises(PathSecurityError):
        HashChainedTraceLedger(TraceLedgerConfig(run_id="hl", path=link, allowed_root=real_dir))
    with pytest.raises(PathSecurityError):
        HashChainedTraceLedger(
            TraceLedgerConfig(run_id="hl-at", path=link, allowed_root=real_dir, atomic_write=True)
        )
    assert orig.read_bytes() == b"DO_NOT_TRUNCATE"

    # DEL (0x7f) character rejected
    with pytest.raises(PathSecurityError):
        validate_safe_path(f"{real_dir}/bad\x7fname.jsonl", allowed_root=real_dir)

    # TraceSummaryAggregator.from_jsonl opens the ledger file EXACTLY ONCE (no verify-then-use)
    from mars_titan.v15.tier_b import v15_observability_traces as mod

    lp = real_dir / "single_open.jsonl"
    with HashChainedTraceLedger(
        TraceLedgerConfig(run_id="so", path=lp, allowed_root=real_dir)
    ) as led:
        led.append("step_telemetry", {"step": 0, "family": "F1", "slot_id": 0, "metrics": {"x": 1}})
    open_calls = 0
    orig_open = mod._open_regular_nofollow

    def _counting_open(*args: object, **kwargs: object) -> int:
        nonlocal open_calls
        open_calls += 1
        return orig_open(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(mod, "_open_regular_nofollow", _counting_open)
    summary = TraceSummaryAggregator.from_jsonl(lp, allowed_root=real_dir, verify=True)
    assert open_calls == 1
    assert summary.entry_count == 1
    assert summary.verified is True
    assert summary.truncated is False


def test_p1_2_and_p2_1_overflow_float_1e400_neg_zero_and_noncanonical_snapshot(
    tmp_path: Path,
) -> None:
    """[P1-2] & [P2-1] Reject 1e400/-1e400, forged -0.0, CRLF, spaces, and 1.00."""
    for lit in ('{"x":1e400}', '{"x":-1e400}'):
        with pytest.raises(NonFiniteJsonError):
            canonical_json_loads(lit)
        p_led = tmp_path / "ov.jsonl"
        p_led.write_text(lit + "\n", encoding="utf-8")
        vr = verify_trace_ledger(p_led, allowed_root=tmp_path)
        assert vr.ok is False
        assert vr.reason == "NONFINITE_JSON_CONSTANT"
        ok, reason, _ = verify_forensic_snapshot(p_led, allowed_root=tmp_path)
        assert ok is False and reason is not None and reason.startswith("INVALID_JSON:")

    # Forged -0.0 WITH recomputed hash rejected as NON_CANONICAL_ENCODING
    payload_obj = {
        "event_type": "ev",
        "max_parallel": 1,
        "mode": "mode_a_dev",
        "payload": {"z": -0.0},
        "prev_hash": GENESIS_HASH,
        "run_id": "forged",
        "rung": "rung1",
        "schema_version": "v15.obs.1.0",
        "seq": 0,
        "slot_id": 0,
        "ts_utc": "2023-06-01T00:00:00.000000Z",
    }
    cp = json.dumps(payload_obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    assert "-0.0" in cp
    eh = hashlib.sha256((GENESIS_HASH + "\n" + cp).encode("utf-8")).hexdigest()
    forged_line = json.dumps(
        {**payload_obj, "entry_hash": eh}, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    )
    p_forged = tmp_path / "forged_neg0.jsonl"
    p_forged.write_text(forged_line + "\n", encoding="utf-8")
    vf = verify_trace_ledger(p_forged, allowed_root=tmp_path)
    assert vf.ok is False and vf.reason == "NON_CANONICAL_ENCODING"

    # Forensic snapshot: CRLF, space, 1.00, and forged -0.0 all rejected
    brk = AnomalyCircuitBreaker(
        CircuitBreakerConfig(strict_raise=False, snapshot_dir=tmp_path, allowed_root=tmp_path)
    )
    ev = brk.trip(
        trigger_code=TriggerCode.GRAD_EXPLOSION,
        offending_module="m",
        step=0,
        reason="boom",
        metrics={"g": 1.0},
    )
    assert ev.snapshot_path is not None
    raw_snap = Path(ev.snapshot_path).read_bytes()
    for name, mutated in (
        ("crlf.json", raw_snap[:-1] + b"\r\n"),
        ("space.json", raw_snap.replace(b":", b": ", 1)),
        ("one00.json", raw_snap.replace(b'"g":1.0', b'"g":1.00')),
    ):
        mp = tmp_path / name
        mp.write_bytes(mutated)
        ok, reason, _ = verify_forensic_snapshot(mp, allowed_root=tmp_path)
        assert ok is False and reason == "NON_CANONICAL_ENCODING", (name, ok, reason)

    snap_body = {"a": -0.0}
    sc = json.dumps(snap_body, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    ssha = hashlib.sha256(sc.encode("utf-8")).hexdigest()
    p_sneg = tmp_path / "snap_neg0.json"
    p_sneg.write_text(
        json.dumps({"a": -0.0, "snapshot_sha256": ssha}, sort_keys=True, separators=(",", ":"))
        + "\n",
        encoding="utf-8",
    )
    ok_n, reason_n, _ = verify_forensic_snapshot(p_sneg, allowed_root=tmp_path)
    assert ok_n is False and reason_n == "NON_CANONICAL_ENCODING"


def test_p1_3_breaker_ring_summaries_no_double_escape(tmp_path: Path) -> None:
    """[P1-3] NaN inside ledger recent_ring_summaries stays literal IEEE_TAG_NAN (no double-esc)."""
    lp = tmp_path / "ring.jsonl"
    with HashChainedTraceLedger(
        TraceLedgerConfig(run_id="r", path=lp, allowed_root=tmp_path, nonfinite_mode="tag")
    ) as led:
        led.append("step_telemetry", {"step": 0, "loss": math.nan, "inf": math.inf})
        brk = AnomalyCircuitBreaker(
            CircuitBreakerConfig(strict_raise=False, snapshot_dir=tmp_path, allowed_root=tmp_path),
            ledger=led,
        )
        ev = brk.trip(
            trigger_code=TriggerCode.NAN_OR_INF,
            offending_module="head",
            step=0,
            reason="nan loss",
            metrics={"bad_float": math.nan},
        )
    assert ev.snapshot["metrics"]["bad_float"] == IEEE_TAG_NAN
    ring_p = ev.snapshot["recent_ring_summaries"][0]["payload"]
    assert ring_p["loss"] == IEEE_TAG_NAN
    assert ring_p["inf"] == IEEE_TAG_POS_INF
    assert ev.snapshot_path is not None
    ok, _, disk_obj = verify_forensic_snapshot(ev.snapshot_path, allowed_root=tmp_path)
    assert ok and disk_obj is not None
    assert disk_obj["recent_ring_summaries"][0]["payload"]["loss"] == IEEE_TAG_NAN


def test_p1_4_failed_rotation_keeps_fd_open_and_rotated_resume(tmp_path: Path) -> None:
    """[P1-4] Symlink rotation keeps _fd open; rotated ledgers resume cleanly (incl. eviction)."""
    # 1. Failed rotation keeps self._fd open for subsequent smaller appends
    p = tmp_path / "seg.jsonl"
    target = tmp_path / "outside.txt"
    target.write_text("keep", encoding="utf-8")
    (tmp_path / "seg.rot000001.jsonl").symlink_to(target)
    with HashChainedTraceLedger(
        TraceLedgerConfig(run_id="rotfail", path=p, allowed_root=tmp_path, max_bytes_per_file=900)
    ) as led:
        led.append("ev", {"m": "a"})
        with pytest.raises(PathSecurityError):
            led.append("ev", {"m": "x" * 700})
        # Smaller append that fits within max_bytes_per_file MUST still succeed (no AssertionError!)
        e2 = led.append("ev", {"m": "b"})
        assert e2["seq"] == 1
    assert verify_trace_ledger(p, allowed_root=tmp_path).ok is True

    # 2. Resume rotated ledger with rot000001 intact
    d2 = tmp_path / "rot_resume"
    d2.mkdir()
    p2 = d2 / "chain.jsonl"
    with HashChainedTraceLedger(
        TraceLedgerConfig(
            run_id="rr", path=p2, allowed_root=d2, max_entries_per_file=2, max_rotated_files=8
        )
    ) as led2:
        for i in range(5):
            led2.append("ev", {"i": i})
        prev_head = led2.head_hash
    with HashChainedTraceLedger(
        TraceLedgerConfig(
            run_id="rr",
            path=p2,
            allowed_root=d2,
            max_entries_per_file=2,
            max_rotated_files=8,
            resume=True,
        )
    ) as led2_r:
        assert led2_r.seq == 5
        assert led2_r.head_hash == prev_head
        e5 = led2_r.append("ev", {"i": 5})
        assert e5["seq"] == 5
        e6 = led2_r.append("ev", {"i": 6})
        assert e6["seq"] == 6
        segs = led2_r.all_segment_paths
    assert verify_rotated_trace_ledgers(segs, allowed_root=d2).ok is True

    # 3. Resume rotated ledger AFTER eviction of rot000001 (min_idx > 1)
    d3 = tmp_path / "rot_evict"
    d3.mkdir()
    p3 = d3 / "chain.jsonl"
    with HashChainedTraceLedger(
        TraceLedgerConfig(
            run_id="re", path=p3, allowed_root=d3, max_entries_per_file=2, max_rotated_files=2
        )
    ) as led3:
        for i in range(9):
            led3.append("ev", {"i": i})
        assert not (d3 / "chain.rot000001.jsonl").exists()
        head3 = led3.head_hash
    with HashChainedTraceLedger(
        TraceLedgerConfig(
            run_id="re",
            path=p3,
            allowed_root=d3,
            max_entries_per_file=2,
            max_rotated_files=2,
            resume=True,
        )
    ) as led3_r:
        assert led3_r.seq == 9
        assert led3_r.head_hash == head3
        e9 = led3_r.append("ev", {"i": 9})
        assert e9["seq"] == 9

    # 4. Missing middle rotated segment fails closed on resume
    (d2 / "chain.rot000002.jsonl").unlink()
    with pytest.raises(ValueError, match="missing rotated segment"):
        HashChainedTraceLedger(
            TraceLedgerConfig(run_id="rr", path=p2, allowed_root=d2, resume=True)
        )


def test_p1_5_shewchuk_alternating_cancellation_and_snr() -> None:
    """[P1-5] Exact Shewchuk sum/mean on [1e16, 1.0, -1e16], opposite-anchor merge & SNR."""
    w = OnlineWelfordFP64(track_quantiles=False)
    w.update_batch([1e16, 1.0, -1e16])
    assert w.sum == 1.0
    assert w.mean == pytest.approx(1.0 / 3.0, rel=1e-15, abs=1e-16)
    hi, lo = w.mean_dd
    assert abs((Fraction(hi) + Fraction(lo)) - Fraction(1, 3)) < Fraction(1, 10**30)

    # Even when m2 overflows at 1e300, mean & sum remain exact!
    w_big = OnlineWelfordFP64(track_quantiles=False)
    w_big.update_batch([1e300, 1.0, -1e300])
    assert w_big.sum == 1.0
    assert w_big.mean == pytest.approx(1.0 / 3.0, rel=1e-15)

    # Opposite-anchor merge
    wa = OnlineWelfordFP64(track_quantiles=False)
    wb = OnlineWelfordFP64(track_quantiles=False)
    wa.update_batch([1e16, 1e16 + 2.0])
    wb.update_batch([-1e16, 1.0])
    wa.merge(wb)
    assert wa.sum == 1e16 + 3.0
    assert wa.mean == 2500000000000000.75

    # DataSourceQualityObserver causal SNR on [1e16, 1.0, -1e16, 0.5]
    dso = DataSourceQualityObserver(mode=TraceMode.MODE_A_DEV, snr_window=8)
    ts = [1_600_000_000_000_000_000 + i * 60_000_000_000 for i in range(4)]
    rep = dso.observe(
        step=0,
        source="candles",
        fm8_bucket=17,
        presence=[1, 1, 1, 1],
        timestamps_ns=ts,
        values=[1e16, 1.0, -1e16, 0.5],
    )
    assert rep["causal_snr_linear"] == pytest.approx(1.0 / 9e32, rel=1e-12)


def test_p1_6_immutable_receipts_and_isolated_ledger_ring() -> None:
    """[P1-6] Mutating returned ledger entries fails to mutate ring; snapshots/summaries frozen."""
    led = HashChainedTraceLedger(TraceLedgerConfig(run_id="iso"))
    e0 = led.append("ev", {"x": 1.0, "nested": [1, 2]})
    e0["payload"]["x"] = 999.0
    e0["payload"]["nested"].append(3)
    e0["entry_hash"] = "f" * 64
    snap = led.ring_snapshot()
    assert snap[0]["payload"]["x"] == 1.0
    assert snap[0]["payload"]["nested"] == [1, 2]
    assert snap[0]["entry_hash"] == led.head_hash
    snap[0]["payload"]["x"] = -1.0
    assert led.ring_snapshot()[0]["payload"]["x"] == 1.0

    brk = AnomalyCircuitBreaker(CircuitBreakerConfig(strict_raise=False), ledger=led)
    ev = brk.trip(trigger_code=TriggerCode.SO2_DRIFT, offending_module="f2", step=0, reason="drift")
    with pytest.raises(TypeError):
        ev.snapshot["step"] = 999999  # type: ignore[index]
    with pytest.raises(TypeError):
        ev.snapshot["metrics"]["k"] = 1  # type: ignore[index]
    mut_copy = ev.snapshot_dict()
    mut_copy["step"] = 123
    assert ev.snapshot["step"] == 0

    col = StepTelemetryCollector(StepTelemetryConfig(enabled=True, flush_every=1), ledger=led)
    col.record_step(step=0, host_scalars={"loss": 0.5})
    summ = col.summarize()
    with pytest.raises(TypeError):
        summ.metrics["loss"] = {}  # type: ignore[index]
    d_copy = summ.to_dict()
    d_copy["metrics"]["loss"] = {}
    assert "mean" in summ.metrics["loss"]


def test_p1_7_p1_8_p1_9_moe_mask_sparse_grads_and_wakeup_nan() -> None:
    """[P1-7], [P1-8], [P1-9] MoE bool mask, sparse Embedding grads, & wake-up NaN vs vanishing."""
    # P1-7: int8(-1) ERA_ABSENT mask MUST be rejected with TypeError
    moe = MoERouterObserver(num_experts=2)
    probs = torch.tensor([[0.5, 0.5], [0.5, 0.5]], dtype=torch.float32)
    with pytest.raises(TypeError):
        moe.observe(step=0, probs=probs, valid_mask=torch.tensor([1, -1], dtype=torch.int8))
    with pytest.raises(TypeError):
        moe.observe(step=0, probs=probs, valid_mask=torch.tensor([1.0, 0.0], dtype=torch.float32))

    # P1-8: nn.Embedding(sparse=True) works cleanly across all observers & digest
    emb = nn.Embedding(8, 4, sparse=True)
    with torch.no_grad():
        emb.weight.zero_()
    out = emb(torch.tensor([1, 3], dtype=torch.long)).sum()
    out.backward()
    assert emb.weight.grad is not None and emb.weight.grad.is_sparse

    dig = compute_param_grad_digest(emb)
    assert dig["num_grads"] == 1 and dig["grad_sha256"] is not None

    gobs = GradientWeightObserver()
    grep = gobs.observe(emb, step=0)
    assert grep["global"]["grad_l2_norm"] == pytest.approx(math.sqrt(8.0), rel=1e-6)
    assert grep["global"]["grad_zero_fraction"] == pytest.approx(24.0 / 32.0, abs=1e-12)
    assert grep["global"]["grad_finite_fraction"] == 1.0

    for rmode in ("fp64_exact", "fp32_foreach"):
        col = StepTelemetryCollector(
            StepTelemetryConfig(
                enabled=True, flush_every=1, reduction_mode=rmode, include_hardware_on_flush=False
            )
        )
        fl = col.record_step(step=0, module=emb)
        assert fl is not None
        assert fl[0]["metrics"]["grad_l2_norm"] == pytest.approx(math.sqrt(8.0), rel=1e-5)

    wm_sp = SingleZeroWakeUpMonitor(max_silent_steps=2, strict_init_zero=True)
    wm_sp.register("emb.weight", emb.weight, family="F1")
    wrep_sp = wm_sp.step(0)
    assert wrep_sp["adapters"]["emb.weight"]["grad_linf"] == pytest.approx(1.0, rel=1e-6)
    assert wrep_sp["adapters"]["emb.weight"]["first_nonzero_grad_step"] == 0

    # P1-9: NaN gradient on SingleZeroWakeUpMonitor trips NAN_OR_INF (NEVER SILENT_VANISHING!)
    brk = AnomalyCircuitBreaker(CircuitBreakerConfig(strict_raise=False))
    wm_nan = SingleZeroWakeUpMonitor(max_silent_steps=1, strict_init_zero=True, breaker=brk)
    w_zero = nn.Parameter(torch.zeros(4, dtype=torch.float32))
    wm_nan.register("w_out", w_zero, family="F1")
    w_zero.grad = torch.tensor([0.0, math.nan, 0.0, 0.0], dtype=torch.float32)
    wrep_nan = wm_nan.step(0)
    assert wrep_nan["adapters"]["w_out"]["alert"] == "nonfinite_detected"
    assert wrep_nan["adapters"]["w_out"]["consecutive_zero_grad_steps"] == 0
    assert brk.trigger_counts[TriggerCode.NAN_OR_INF.value] == 1
    assert brk.trigger_counts[TriggerCode.SILENT_VANISHING.value] == 0


def test_p2_2_to_p2_7_warnings_attention_atomicity_bools_truncation_and_contracts() -> None:
    """[P2-2..P2-7] Zero overflow warnings, attention simplex, atomicity, bools & contracts."""
    # P2-2: 1e308 inputs emit zero NumPy RuntimeWarning (enforced under pytest -W error)
    dso = DataSourceQualityObserver(mode=TraceMode.MODE_A_DEV)
    ts4 = [1_600_000_000_000_000_000 + i * 60_000_000_000 for i in range(4)]
    rep_ov = dso.observe(
        step=0,
        source="candles",
        fm8_bucket=17,
        presence=[1, 1, 1, 1],
        timestamps_ns=ts4,
        values=[0.0, 1e308, 1e308, 1.0],
    )
    assert rep_ov["causal_snr_linear"] is not None

    brk_rl = AnomalyCircuitBreaker(CircuitBreakerConfig(strict_raise=False))
    rl = PostTrainRLObserver(breaker=brk_rl)
    r_pos = rl.observe(RLStepMetrics(step=0, q_cal=np.array([1e308]), v_dfl=np.array([-1e308])))
    assert r_pos["calql_safety_breach"] is False
    r_neg = rl.observe(RLStepMetrics(step=1, q_cal=np.array([-1e308]), v_dfl=np.array([1e308])))
    assert r_neg["calql_safety_breach"] is True
    assert brk_rl.trigger_counts[TriggerCode.CALQL_SAFETY_BREACH.value] == 1

    # P2-3: AttentionStabilityObserver empty tensor, unnormalized probs, fully-masked row exclusion
    aobs = AttentionStabilityObserver()
    with pytest.raises(ValueError, match="Empty attn_probs"):
        aobs.observe(step=0, attn_probs=torch.empty(0, 2, 4, 4, dtype=torch.float32))
    with pytest.raises(ValueError, match="Empty pre_softmax_logits"):
        aobs.observe(step=0, pre_softmax_logits=torch.empty(0, 2, 4, 4, dtype=torch.float32))
    with pytest.raises(ValueError, match="sum to 1"):
        aobs.observe(step=0, attn_probs=torch.full((1, 1, 2, 2), 5.0, dtype=torch.float32))
    # Row 0 unmasked uniform over 2 keys (entropy = ln 2), row 1 fully masked (-inf)
    lg_m = torch.tensor([[[[0.0, 0.0], [-math.inf, -math.inf]]]], dtype=torch.float32)
    ar = aobs.observe(step=0, pre_softmax_logits=lg_m)
    assert ar["attention_entropy_mean"] == pytest.approx(math.log(2.0), rel=1e-12)
    assert ar["attention_entropy_min"] == pytest.approx(math.log(2.0), rel=1e-12)
    assert math.copysign(1.0, ar["attention_entropy_min"]) > 0.0

    # P2-4: Atomic validation on UncertaintyCalibrationObserver, PostTrainRLObserver, Welford, flush
    uobs = UncertaintyCalibrationObserver()
    with pytest.raises(ValueError, match="0/1"):
        uobs.observe(
            step=0,
            killswitch_triggered=True,
            p_abstain=[0.9],
            conformal_covered=[1, 0, 2],
        )
    assert uobs._ks_total == 0
    assert uobs._abstain_total == 0
    assert uobs._cov_total == 0

    rl_atom = PostTrainRLObserver()
    with pytest.raises(ValueError, match="ratio_clip_fraction"):
        rl_atom.observe(RLStepMetrics(step=0, reward_terms={"u": 5.0}, ratio_clip_fraction=1.5))
    assert rl_atom.reward_total_stats.count == 0
    assert rl_atom.calql_margin_stats.count == 0

    wf_atom = OnlineWelfordFP64(strict_finite=True)
    with pytest.raises(ValueError, match="non-finite"):
        wf_atom.update_batch([1.0, 2.0, math.nan, 4.0])
    assert wf_atom.count == 0

    brk_fl = AnomalyCircuitBreaker(CircuitBreakerConfig(strict_raise=True))
    col_fl = StepTelemetryCollector(
        StepTelemetryConfig(enabled=True, flush_every=10, include_hardware_on_flush=False),
        breaker=brk_fl,
    )
    col_fl.record_step(step=0, host_scalars={"loss": math.nan})
    col_fl.record_step(step=1, host_scalars={"loss": 1.0})
    col_fl.record_step(step=2, host_scalars={"loss": 2.0})
    with pytest.raises(CircuitBreakerTrippedError):
        col_fl.flush()
    assert col_fl.pending_count == 2
    rem = col_fl.flush()
    assert [r["step"] for r in rem] == [1, 2]
    assert [r["metrics"]["loss"] for r in rem] == [1.0, 2.0]

    # P2-5: Boolean coercion rejected everywhere numeric expected
    with pytest.raises(TypeError):
        uobs.observe(
            step=0,
            conformal_covered=[1],
            conformal_label_avail_ts_ns=[True],
            decision_ts_ns=1_600_000_000_000_000_000,
        )
    with pytest.raises(TypeError):
        uobs.observe(step=0, quantiles_19=[True] * 19)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        dso.observe(
            step=0,
            source="candles",
            fm8_bucket=17,
            presence=[1, 1],
            timestamps_ns=ts4[:2],
            values=[True, False],
        )
    with pytest.raises(TypeError):
        rl_atom.observe(RLStepMetrics(step=0, q_cal=[True], v_dfl=[False]))

    # P2-6: summarize() explicitly marks truncated=True & verified=False when ring overflows
    led_small = HashChainedTraceLedger(TraceLedgerConfig(run_id="trunc", ring_buffer_size=4))
    col_small = StepTelemetryCollector(
        StepTelemetryConfig(enabled=True, flush_every=1, include_hardware_on_flush=False),
        ledger=led_small,
    )
    for st_i in range(10):
        col_small.record_step(step=st_i, host_scalars={"loss": float(st_i)})
    summ = col_small.summarize()
    assert summ.entry_count == 4
    assert summ.total_events_emitted == 10
    assert summ.truncated is True
    assert summ.verified is False

    # P2-7: bad deterministic_clock, masked regime_id=-1, longest-prefix family, empty snapshot keys
    led_badclk = HashChainedTraceLedger(
        TraceLedgerConfig(run_id="clk", deterministic_clock=lambda: "not-a-timestamp")
    )
    with pytest.raises(ValueError):
        led_badclk.append("ev", {"a": 1})

    moe = MoERouterObserver(num_experts=2)
    mrep = moe.observe(
        step=0,
        probs=torch.tensor([[0.6, 0.4], [0.0, 0.0]], dtype=torch.float32),
        valid_mask=torch.tensor([True, False], dtype=torch.bool),
        fm8_partition_ids=[17, -1],
        regime_ids=[0, -1],
    )
    assert mrep["active_tokens"] == 1

    gw = GradientWeightObserver(param_family_map={"enc": "F1", "enc.symp": "F2"})
    assert gw._resolve_family("enc.symp.weight") == "F2"
    assert gw._resolve_family("enc.norm.weight") == "F1"

    empty_snap = DataSourceQualityObserver().bucket_snapshot("candles", 17)
    assert {"fresh_share", "stale_pit_share", "era_absent_share"}.issubset(empty_snap.keys())
    assert empty_snap["fresh_share"] == 0.0


# ---------------------------------------------------------------------------
# 10. Pass-3 Adversarial Remediation Regression Tests (All 9 Pass-2 Findings)
# ---------------------------------------------------------------------------


def test_pass3_p0_1_enforce_legacy_resets_and_asymmetric_cudnn_import() -> None:
    """[Pass2 P0-1] enforce_strict_ieee_fp32 clears legacy knobs; import keeps asym cudnn."""
    repo_root = Path(__file__).resolve().parents[2]
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env["PYTHONPATH"] = str(repo_root / "src")
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"

    def _run(code: str) -> str:
        proc = subprocess.run(
            [sys.executable, "-W", "error", "-c", code],
            env=env,
            capture_output=True,
            text=True,
            check=False,
            timeout=60,
        )
        assert proc.returncode == 0, f"code={code!r}\nstdout={proc.stdout}\nstderr={proc.stderr}"
        return proc.stdout.strip()

    # 1. Option A (#2657): bare import leaves all 9 PyTorch fp32_precision knobs unmutated (pure)
    #    with zero warnings; explicit enforce_strict_ieee_fp32() brings all 9 knobs to compliance.
    out_clean = _run(
        "import torch\n"
        "_snap = lambda: (\n"
        "    torch.backends.fp32_precision,\n"
        "    torch.backends.cuda.matmul.fp32_precision,\n"
        "    torch.backends.cudnn.fp32_precision,\n"
        "    torch.backends.cudnn.conv.fp32_precision,\n"
        "    torch.backends.cudnn.rnn.fp32_precision,\n"
        "    torch.backends.mkldnn.fp32_precision,\n"
        "    torch.backends.mkldnn.matmul.fp32_precision,\n"
        "    torch.backends.mkldnn.conv.fp32_precision,\n"
        "    torch.backends.mkldnn.rnn.fp32_precision,\n"
        ")\n"
        "pre = _snap()\n"
        "from mars_titan.v15.tier_b import v15_observability_traces as m\n"
        "assert _snap() == pre, f'Import mutated knobs: {pre} -> {_snap()}'\n"
        "m.enforce_strict_ieee_fp32()\n"
        "p = m.snapshot_precision_policy_1934()\n"
        "assert p['compliant'] is True, p\n"
        "assert _snap() == ('ieee',) * 9, _snap()\n"
        "m.assert_strict_ieee_fp32_runtime()\n"
        "print('CLEAN_OK')"
    )
    assert out_clean == "CLEAN_OK"

    # 2. Legacy high / medium / cuda.matmul.allow_tf32=True / cudnn.allow_tf32=True
    #    must ALL be restored to compliant=True by enforce_strict_ieee_fp32()!
    legacy_script = """
import torch
from mars_titan.v15.tier_b import v15_observability_traces as m
for label, fn in [
    ("high", lambda: torch.set_float32_matmul_precision("high")),
    ("medium", lambda: torch.set_float32_matmul_precision("medium")),
    ("mm_tf32", lambda: setattr(torch.backends.cuda.matmul, "allow_tf32", True)),
    ("cd_tf32", lambda: setattr(torch.backends.cudnn, "allow_tf32", True)),
]:
    fn()
    try:
        m.assert_strict_ieee_fp32_runtime()
        raise AssertionError(f"Expected breach for {label}")
    except m.PrecisionBreach1934Error:
        pass
    m.enforce_strict_ieee_fp32()
    pol = m.snapshot_precision_policy_1934()
    assert pol["compliant"] is True, f"{label}: {pol}"
    assert pol["float32_matmul_precision"] == "highest", f"{label}: {pol}"
    m.assert_strict_ieee_fp32_runtime()
print("LEGACY_OK")
"""
    assert _run(legacy_script) == "LEGACY_OK"

    # 3. All 5 asymmetric pre-import cudnn.{conv,rnn} mutations MUST be preserved (NOT wiped!)
    asym_cases = [
        (
            "allow_false_then_conv_tf32",
            "torch.backends.cudnn.allow_tf32 = False\n"
            "torch.backends.cudnn.conv.fp32_precision = 'tf32'",
            ("tf32", "none"),
        ),
        (
            "allow_false_then_rnn_tf32",
            "torch.backends.cudnn.allow_tf32 = False\n"
            "torch.backends.cudnn.rnn.fp32_precision = 'tf32'",
            ("none", "tf32"),
        ),
        (
            "conv_ieee_rnn_default_tf32",
            "torch.backends.cudnn.conv.fp32_precision = 'ieee'",
            ("ieee", "tf32"),
        ),
        (
            "rnn_ieee_conv_default_tf32",
            "torch.backends.cudnn.rnn.fp32_precision = 'ieee'",
            ("tf32", "ieee"),
        ),
        (
            "conv_tf32_rnn_ieee",
            "torch.backends.cudnn.conv.fp32_precision = 'tf32'\n"
            "torch.backends.cudnn.rnn.fp32_precision = 'ieee'",
            ("tf32", "ieee"),
        ),
    ]
    for label, setup_code, expected_pair in asym_cases:
        script = (
            "import torch\n"
            "if not (hasattr(torch.backends.cudnn, 'conv') and "
            "hasattr(torch.backends.cudnn.conv, 'fp32_precision')):\n"
            "    print('SKIP_NO_API'); raise SystemExit(0)\n"
            f"{setup_code}\n"
            "from mars_titan.v15.tier_b import v15_observability_traces as m\n"
            "post = (torch.backends.cudnn.conv.fp32_precision, "
            "torch.backends.cudnn.rnn.fp32_precision)\n"
            f"assert post == {expected_pair!r}, f'{label}: got {{post}}'\n"
            "pol = m.snapshot_precision_policy_1934()\n"
            f"assert pol['compliant'] is False, f'{label}: falsely compliant {{pol}}'\n"
            "m.enforce_strict_ieee_fp32()\n"
            "assert m.snapshot_precision_policy_1934()['compliant'] is True\n"
            "print('ASYM_OK')\n"
        )
        res = _run(script)
        assert res in ("ASYM_OK", "SKIP_NO_API"), (label, res)

    # 4. Pre-import single-knob fp32_precision mutations import cleanly & remain detected
    for knob_stmt in (
        "torch.backends.cuda.matmul.fp32_precision = 'tf32'",
        "torch.backends.cudnn.fp32_precision = 'tf32'",
        "torch.backends.mkldnn.matmul.fp32_precision = 'bf16'",
        "torch.backends.fp32_precision = 'tf32'",
    ):
        script = (
            "import torch\n"
            f"{knob_stmt}\n"
            "from mars_titan.v15.tier_b import v15_observability_traces as m\n"
            "pol = m.snapshot_precision_policy_1934()\n"
            "assert pol['compliant'] is False, pol\n"
            "m.enforce_strict_ieee_fp32()\n"
            "assert m.snapshot_precision_policy_1934()['compliant'] is True\n"
            "print('KNOB_OK')\n"
        )
        assert _run(script) == "KNOB_OK"


def test_pass3_p0_2_multistream_cuda_phase_timer_order_no_crash() -> None:
    """[Pass2 P0-2] Reverse query/sync prevents elapsed_time RuntimeError on multi-stream timers."""
    if not torch.cuda.is_available():
        # CPU path still exercises reverse multi-phase + re-entrant phase recording cleanly
        col_cpu = StepTelemetryCollector(
            StepTelemetryConfig(enabled=True, flush_every=4, include_hardware_on_flush=False)
        )
        with col_cpu.phase_timer("fwd"):
            _ = 1 + 1
        with col_cpu.phase_timer("bwd"):
            _ = 2 + 2
        with col_cpu.phase_timer("fwd"):
            _ = 3 + 3
        col_cpu.record_step(step=0, host_scalars={"loss": 0.5})
        fl_c = col_cpu.flush()
        assert fl_c[0]["step_ms_breakdown"]["fwd"] >= 0.0
        assert fl_c[0]["step_ms_breakdown"]["bwd"] >= 0.0
        return

    dev = torch.device("cuda:0")
    s1 = torch.cuda.Stream(device=dev)
    s2 = torch.cuda.Stream(device=dev)

    # Case 1d: fast fwd + slow bwd on s1, record_step with tensor_scalar on s2
    col_d = StepTelemetryCollector(
        StepTelemetryConfig(
            enabled=True, flush_every=4, use_cuda_events=True, include_hardware_on_flush=False
        ),
        device=dev,
    )
    with torch.cuda.stream(s1):
        with col_d.phase_timer("fwd", is_cuda=True):
            _ = torch.ones(4, device=dev) + 1.0
        with col_d.phase_timer("bwd", is_cuda=True):
            torch.cuda._sleep(80_000_000)
    with torch.cuda.stream(s2):
        col_d.record_step(step=0, tensor_scalars={"v": torch.tensor(3.5, device=dev)})
    fl_d = col_d.flush()
    assert fl_d[0]["step_ms_breakdown"]["bwd"] > 0.0
    assert fl_d[0]["metrics"]["v"] == pytest.approx(3.5)

    # Case 1e: fast data + slow fwd on s1, host_scalars-only record_step on default stream
    col_e = StepTelemetryCollector(
        StepTelemetryConfig(
            enabled=True, flush_every=4, use_cuda_events=True, include_hardware_on_flush=False
        ),
        device=dev,
    )
    with torch.cuda.stream(s1):
        with col_e.phase_timer("data", is_cuda=True):
            _ = torch.ones(4, device=dev) * 2.0
        with col_e.phase_timer("fwd", is_cuda=True):
            torch.cuda._sleep(80_000_000)
    col_e.record_step(step=0, host_scalars={"loss": 1.25})
    fl_e = col_e.flush()
    assert fl_e[0]["step_ms_breakdown"]["fwd"] > 0.0

    # Re-entrant phase: fwd (fast) -> bwd (fast) -> fwd (slow) on s1, record_step on s2
    col_r = StepTelemetryCollector(
        StepTelemetryConfig(
            enabled=True, flush_every=4, use_cuda_events=True, include_hardware_on_flush=False
        ),
        device=dev,
    )
    with torch.cuda.stream(s1):
        with col_r.phase_timer("fwd", is_cuda=True):
            _ = torch.ones(4, device=dev)
        with col_r.phase_timer("bwd", is_cuda=True):
            _ = torch.ones(4, device=dev)
        with col_r.phase_timer("fwd", is_cuda=True):
            torch.cuda._sleep(80_000_000)
    with torch.cuda.stream(s2):
        col_r.record_step(step=0, tensor_scalars={"v": torch.tensor(9.0, device=dev)})
    fl_r = col_r.flush()
    assert fl_r[0]["step_ms_breakdown"]["fwd"] > 0.0


def test_pass3_p0_3_p1_2_p2_1_residual_1934_bypasses_cycles_and_autograd_types() -> None:
    """[Pass2 P0-3, P1-2, P2-1] Neumaier 0-d tensors, nested host_scalars, deque/set/cycle hooks."""
    # P0-3a: NeumaierAccumulatorFP64 rejects 0-d bf16/fp16 Tensor & np.array(float16)
    acc = NeumaierAccumulatorFP64()
    with pytest.raises(PrecisionBreach1934Error):
        acc.add(np.array(1.5, dtype=np.float16))  # type: ignore[arg-type]
    with pytest.raises(PrecisionBreach1934Error):
        acc.add(torch.tensor(1.5, dtype=torch.bfloat16))  # type: ignore[arg-type]
    with pytest.raises(PrecisionBreach1934Error):
        acc.add(torch.tensor(1.5, dtype=torch.float16))  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        acc.add(torch.tensor(True))  # type: ignore[arg-type]
    acc.add(torch.tensor(2.5, dtype=torch.float32))  # type: ignore[arg-type]
    acc.add(np.array(1.5, dtype=np.float64))  # type: ignore[arg-type]
    assert acc.value == pytest.approx(4.0)

    # P0-3b: host_scalars nested Mapping & list-of-dicts blocked even when ledger=None
    col = StepTelemetryCollector(
        StepTelemetryConfig(enabled=True, flush_every=1, include_hardware_on_flush=False)
    )
    for bad_hs in (
        {"nested": {"bad": np.float16(1.0)}},
        {"nested": {"bad": torch.ones(1, dtype=torch.bfloat16)}},
        {"nested": [{"bad": np.float16(1.0)}]},
        {"nested": np.array([np.float16(1.0)], dtype=object)},
    ):
        with pytest.raises(PrecisionBreach1934Error):
            col.record_step(step=0, host_scalars=bad_hs)  # type: ignore[arg-type]

    # P0-3c & P1-2: attach_fp32_module_hooks checks deque/set, blocks cycles, allows shared DAG
    class _PassMod(nn.Module):
        def forward(self, x: object) -> torch.Tensor:
            return torch.ones(1, dtype=torch.float32)

    pm = _PassMod()
    with attach_fp32_module_hooks(pm):
        with pytest.raises(PrecisionBreach1934Error):
            pm(deque([torch.ones(2, dtype=torch.bfloat16)]))
        with pytest.raises(PrecisionBreach1934Error):
            pm({torch.ones(2, dtype=torch.bfloat16)})
        with pytest.raises(PrecisionBreach1934Error):
            pm(frozenset({torch.ones(2, dtype=torch.float16)}))
        cyc: list[object] = []
        cyc.append(cyc)
        with pytest.raises(SecurityViolationError):
            pm(cyc)
        # Non-cyclic shared DAG sublist must still succeed cleanly
        shared = [torch.ones(2, dtype=torch.float32)]
        out_dag = pm([shared, shared])
        assert out_dag.dtype == torch.float32

    # P2-1: Direct StrictFP32AutogradGuard.forward/backward raise TypeError (not AttributeError)
    class _DummyCtx:
        module_ref = None
        allow_fp64 = False
        check_cudnn_tf32 = True

    for bad_in in (None, "x", 123):
        with pytest.raises(TypeError):
            StrictFP32AutogradGuard.forward(_DummyCtx(), bad_in, None, False, True)  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            StrictFP32AutogradGuard.backward(_DummyCtx(), bad_in)  # type: ignore[arg-type]


def test_pass3_p1_1_quoted_secrets_and_additional_secret_keys() -> None:
    """[Pass2 P1-1] Redact quoted inline/JSON secrets & private_pem/hmac/encryption/accessToken2."""
    for key in ("private_pem", "hmac_key", "encryption_key", "accessToken2", "refresh_token_2"):
        red = redact_secrets({key: "SUPER_SECRET_VALUE_42"})
        assert red[key] == REDACTED_SENTINEL, f"Failed to redact key {key!r}"

    # ML token counters remain preserved
    ml_ok = {"n_tokens": 128, "active_tokens": 64, "token_count": 256, "tokens_per_sec": 500.0}
    assert redact_secrets(ml_ok) == ml_ok

    quoted_cases = {
        "pwd_dq": 'error: password="hunter2" happened',
        "pwd_sq": "error: password='hunter2' happened",
        "json_tok": 'payload: {"token": "eyJhbGciOiJIUzI1NiJ9.abc.def"}',
        "apikey_dq": 'cfg api_key="sk_live_9876543210"',
        "hmac_dq": 'cfg hmac_key="deadbeef123456"',
    }
    red_q = redact_secrets(quoted_cases)
    for k, orig in quoted_cases.items():
        assert red_q[k] == REDACTED_SENTINEL, f"Failed to redact {k}: {orig}"

    benign = {"msg": 'step=10 n_tokens="128" loss=0.25'}
    assert redact_secrets(benign) == benign


def test_pass3_p2_2_p2_3_p2_4_isolation_readonly_rot_and_reject_mode_escape(
    tmp_path: Path,
) -> None:
    """[Pass2 P2-2, P2-3, P2-4] Flushed/curve isolation, failed-reopen RuntimeError, reject esc."""
    # P2-2a: StepTelemetryCollector.flush() with ledger=None returns isolated dict copies
    col = StepTelemetryCollector(
        StepTelemetryConfig(enabled=True, flush_every=4, include_hardware_on_flush=False)
    )
    orig_nested = {"k": 1.0}
    col.record_step(step=0, host_scalars={"loss": 1.5, "nested": orig_nested})  # type: ignore[dict-item]
    orig_nested["k"] = -999.0
    fl = col.flush()
    fl[0]["metrics"]["loss"] = 99999.0
    assert col.summarize().metrics["loss"]["mean"] == pytest.approx(1.5)
    assert fl[0]["metrics"]["nested"]["k"] == 1.0

    # P2-2b: SingleZeroWakeUpMonitor.get_curve() returns isolated copies
    wm = SingleZeroWakeUpMonitor(max_silent_steps=5)
    w = nn.Parameter(torch.zeros(2, dtype=torch.float32))
    wm.register("w_out", w, family="F1")
    wm.step(0)
    cv = wm.get_curve("w_out")
    cv[0]["weight_l2"] = 999.0
    assert wm.get_curve("w_out")[0]["weight_l2"] == 0.0

    # P2-3: 0o444 file inside 0o500 dir fails rotation + reopen -> RuntimeError (not AssertionError)
    ro_dir = tmp_path / "ro_dir"
    ro_dir.mkdir()
    lp = ro_dir / "seg.jsonl"
    led = HashChainedTraceLedger(
        TraceLedgerConfig(run_id="ro", path=lp, allowed_root=tmp_path, max_bytes_per_file=900)
    )
    try:
        led.append("ev", {"m": "a"})
        os.chmod(lp, 0o444)
        os.chmod(ro_dir, 0o500)
        if os.geteuid() != 0:
            with pytest.raises(OSError):
                led.append("ev", {"m": "x" * 700})
            with pytest.raises(RuntimeError, match="file descriptor is unavailable"):
                led.append("ev", {"m": "b"})
    finally:
        os.chmod(ro_dir, 0o700)
        if lp.exists():
            os.chmod(lp, 0o600)
        led.close()

    # P2-4: nonfinite_mode="reject" ledger literal "__IEEE_FP_NAN__" escaped inside tag snapshot
    rej_led = HashChainedTraceLedger(TraceLedgerConfig(run_id="rej", nonfinite_mode="reject"))
    rej_led.append("step_telemetry", {"step": 0, "lit_nan": IEEE_TAG_NAN})
    brk = AnomalyCircuitBreaker(
        CircuitBreakerConfig(strict_raise=False, snapshot_dir=tmp_path, allowed_root=tmp_path),
        ledger=rej_led,
    )
    ev = brk.trip(
        trigger_code=TriggerCode.NAN_OR_INF,
        offending_module="head",
        step=0,
        reason="real nan",
        metrics={"bad_nan": math.nan},
    )
    assert ev.snapshot["metrics"]["bad_nan"] == IEEE_TAG_NAN
    ring_lit = ev.snapshot["recent_ring_summaries"][0]["payload"]["lit_nan"]
    assert ring_lit == f"__IEEE_LIT__{IEEE_TAG_NAN}"
    assert ring_lit != ev.snapshot["metrics"]["bad_nan"]
    assert ev.snapshot_path is not None
    ok, reason, _ = verify_forensic_snapshot(ev.snapshot_path, allowed_root=tmp_path)
    assert ok, reason


# ---------------------------------------------------------------------------
# 11. Hypothesis Property-Based Tests (derandomize=True, >= 6 properties -> 11!)
# ---------------------------------------------------------------------------


@settings(derandomize=True, max_examples=50, database=None)
@given(
    offsets=st.lists(
        st.integers(min_value=-1000, max_value=1000).map(lambda k: float(2 * k)),
        min_size=2,
        max_size=40,
    )
)
def test_prop_welford_shift_1e16_exact_against_fraction(offsets: list[float]) -> None:
    base = 1e16
    shifted = [base + d for d in offsets]
    w = OnlineWelfordFP64(track_quantiles=False)
    w.update_batch(shifted)
    exact_d = [Fraction(s) - Fraction(base) for s in shifted]
    n = len(exact_d)
    mu_d = sum(exact_d) / n
    var_exact = float(sum((x - mu_d) ** 2 for x in exact_d) / n)
    assert w.variance(ddof=0) == pytest.approx(var_exact, rel=1e-12, abs=1e-12)
    hi, lo = w.mean_dd
    assert float((Fraction(hi) + Fraction(lo)) - (Fraction(base) + mu_d)) == pytest.approx(
        0.0, abs=1e-12
    )


@settings(derandomize=True, max_examples=50, database=None)
@given(
    xs=st.lists(
        st.floats(min_value=-1e6, max_value=1e6, allow_nan=False, allow_infinity=False),
        min_size=2,
        max_size=50,
    ),
    split_frac=st.floats(min_value=0.0, max_value=1.0),
)
def test_prop_welford_parallel_merge_matches_single_pass(
    xs: list[float], split_frac: float
) -> None:
    k = int(round(split_frac * len(xs)))
    full = OnlineWelfordFP64(track_quantiles=False)
    full.update_batch(xs)
    left = OnlineWelfordFP64(track_quantiles=False)
    right = OnlineWelfordFP64(track_quantiles=False)
    left.update_batch(xs[:k])
    right.update_batch(xs[k:])
    left.merge(right)
    assert left.count == full.count
    assert left.mean == pytest.approx(full.mean, rel=1e-11, abs=1e-11)
    assert left.variance(ddof=0) == pytest.approx(full.variance(ddof=0), rel=1e-10, abs=1e-9)
    assert left.min == full.min
    assert left.max == full.max


@settings(derandomize=True, max_examples=40, database=None)
@given(
    xs=st.lists(
        st.floats(min_value=-1e4, max_value=1e4, allow_nan=False, allow_infinity=False),
        min_size=1,
        max_size=80,
    ),
    qs=st.lists(st.floats(min_value=0.0, max_value=1.0), min_size=2, max_size=10),
)
def test_prop_quantile_sketch_monotone_and_bounded(xs: list[float], qs: list[float]) -> None:
    w = OnlineWelfordFP64(quantile_bins=16)
    w.update_batch(xs)
    qs_sorted = sorted(qs)
    vals = [w.quantile(q) for q in qs_sorted]
    for v in vals:
        assert w.min <= v <= w.max
    for a, b in zip(vals[:-1], vals[1:], strict=True):
        assert a <= b


@settings(derandomize=True, max_examples=40, database=None)
@given(
    n_entries=st.integers(min_value=1, max_value=6),
    byte_seed=st.integers(min_value=0, max_value=100_000),
    bit_idx=st.integers(min_value=0, max_value=7),
)
def test_prop_ledger_single_bit_flip_always_detected(
    tmp_path_factory: pytest.TempPathFactory,
    n_entries: int,
    byte_seed: int,
    bit_idx: int,
) -> None:
    d = tmp_path_factory.mktemp("bitflip")
    p = d / "chain.jsonl"
    clock = _make_fixed_clock()
    with HashChainedTraceLedger(
        TraceLedgerConfig(run_id="prop", path=p, allowed_root=d, deterministic_clock=clock)
    ) as ledger:
        for i in range(n_entries):
            ledger.append("ev", {"i": i, "v": i * 0.25})
    data = bytearray(p.read_bytes())
    pos = byte_seed % len(data)
    data[pos] ^= 1 << bit_idx
    p.write_bytes(bytes(data))
    res = verify_trace_ledger(p, allowed_root=d)
    assert res.ok is False
    assert res.first_bad_line is not None and 1 <= res.first_bad_line <= n_entries + 1


@settings(derandomize=True, max_examples=50, database=None)
@given(
    pairs=st.lists(
        st.tuples(
            st.text(alphabet="abcdefghijklmnopqrstuvwxyz0123456789_", min_size=1, max_size=12),
            st.one_of(
                st.floats(allow_nan=True, allow_infinity=True),
                st.integers(min_value=-(10**9), max_value=10**9),
                st.text(max_size=20),
                st.booleans(),
                st.none(),
            ),
        ),
        min_size=1,
        max_size=12,
        unique_by=lambda kv: kv[0],
    )
)
def test_prop_canonical_json_key_order_invariant_and_strict(
    pairs: list[tuple[str, object]],
) -> None:
    d_fwd = dict(pairs)
    d_rev = dict(reversed(pairs))
    s_fwd = canonical_json_dumps(d_fwd, nonfinite_mode="tag")
    s_rev = canonical_json_dumps(d_rev, nonfinite_mode="tag")
    assert s_fwd == s_rev
    parsed = canonical_json_loads(s_fwd)
    assert set(parsed.keys()) == set(d_fwd.keys())


@settings(derandomize=True, max_examples=40, database=None)
@given(
    secret_key=st.sampled_from(["api_key", "token", "password", "client_secret", "private_key"]),
    secret_val=st.text(
        alphabet="ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789",
        min_size=12,
        max_size=40,
    ),
)
def test_prop_secret_redaction_never_leaks_plaintext(secret_key: str, secret_val: str) -> None:
    obj = {"outer": {secret_key: secret_val}, "n_tokens": 128}
    dumped = canonical_json_dumps(obj, redact=True)
    assert secret_val not in dumped
    assert REDACTED_SENTINEL in dumped
    assert '"n_tokens":128' in dumped


@settings(derandomize=True, max_examples=40, database=None)
@given(
    logits_rows=st.lists(
        st.lists(
            st.floats(min_value=-20.0, max_value=20.0, allow_nan=False, allow_infinity=False),
            min_size=2,
            max_size=8,
        ),
        min_size=1,
        max_size=12,
    )
)
def test_prop_moe_entropy_and_gini_bounds(logits_rows: list[list[float]]) -> None:
    n_exp = len(logits_rows[0])
    aligned = [r[:n_exp] + [0.0] * max(0, n_exp - len(r)) for r in logits_rows]
    t = torch.tensor(aligned, dtype=torch.float32)
    obs = MoERouterObserver(num_experts=n_exp)
    rep = obs.observe(step=0, logits=t)
    assert 0.0 <= rep["normalized_entropy"] <= 1.0 + 1e-12
    assert 0.0 <= rep["gini"] <= (n_exp - 1.0) / n_exp + 1e-12
    assert sum(rep["expert_shares"]) == pytest.approx(1.0, abs=1e-12)


@settings(derandomize=True, max_examples=40, database=None)
@given(
    angles=st.lists(
        st.floats(min_value=-1e4, max_value=1e4, allow_nan=False, allow_infinity=False),
        min_size=1,
        max_size=16,
    )
)
def test_prop_so2_exact_rotations_have_near_zero_drift(angles: list[float]) -> None:
    th = torch.tensor(angles, dtype=torch.float64)
    cs = torch.stack((torch.cos(th), torch.sin(th)), dim=-1)
    obs = SymplecticSO2Observer(ortho_tol=1e-12, det_tol=1e-12)
    rep = obs.observe_phase_pairs(cs, step=0)
    assert rep["drift_alert"] is False
    assert rep["ortho_frob_max"] < 1e-13
    assert rep["det_drift_max"] < 1e-13
    assert rep["reflection_count"] == 0


@settings(derandomize=True, max_examples=40, database=None)
@given(
    raw_q=st.lists(
        st.floats(min_value=-100.0, max_value=100.0, allow_nan=False, allow_infinity=False),
        min_size=19,
        max_size=19,
    ),
    swap_idx=st.integers(min_value=0, max_value=17),
)
def test_prop_19q_crossing_detector_exact(raw_q: list[float], swap_idx: int) -> None:
    qs = sorted(raw_q)
    obs = UncertaintyCalibrationObserver()
    r_ok = obs.observe(step=0, quantiles_19=np.array(qs, dtype=np.float64))
    assert r_ok["quantile_crossing_count"] == 0
    if qs[swap_idx] < qs[swap_idx + 1]:
        qs[swap_idx], qs[swap_idx + 1] = qs[swap_idx + 1], qs[swap_idx]
        r_bad = obs.observe(step=1, quantiles_19=np.array(qs, dtype=np.float64))
        assert r_bad["quantile_crossing_count"] == 1
        assert r_bad["quantile_crossing_alert"] is True


@settings(derandomize=True, max_examples=50, database=None)
@given(
    smalls=st.lists(
        st.floats(min_value=-100.0, max_value=100.0, allow_nan=False, allow_infinity=False),
        min_size=1,
        max_size=12,
    ),
    huge_exp=st.integers(min_value=14, max_value=22),
)
def test_prop_welford_alternating_cancellation_exact(smalls: list[float], huge_exp: int) -> None:
    """Shewchuk expansion eliminates total cancellation across +10^k / small / -10^k."""
    huge = float(10**huge_exp)
    seq = [huge, *smalls, -huge]
    w = OnlineWelfordFP64(track_quantiles=False)
    w.update_batch(seq)
    exact_sum = sum(Fraction(x) for x in smalls)
    exact_mean = exact_sum / len(seq)
    assert float(Fraction(w.sum) - exact_sum) == pytest.approx(0.0, abs=1e-12)
    hi, lo = w.mean_dd
    assert float((Fraction(hi) + Fraction(lo)) - exact_mean) == pytest.approx(0.0, abs=1e-15)


@settings(derandomize=True, max_examples=40, database=None)
@given(
    secret_key=st.sampled_from(
        [
            "accessToken",
            "refreshToken",
            "jwtToken",
            "dbPwd",
            "userPassphrase",
            "access_tokens",
            "session_tokens",
        ]
    ),
    secret_val=st.text(
        alphabet="ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789",
        min_size=10,
        max_size=32,
    ),
)
def test_prop_camelcase_and_plural_secret_redaction(secret_key: str, secret_val: str) -> None:
    """CamelCase & plural secret keys never leak plaintext while ML counters stay intact."""
    dumped = canonical_json_dumps(
        {secret_key: secret_val, "n_tokens": 42, "tokens_per_sec": 99.5}, redact=True
    )
    assert secret_val not in dumped
    assert REDACTED_SENTINEL in dumped
    assert '"n_tokens":42' in dumped

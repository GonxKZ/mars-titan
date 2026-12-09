#!/usr/bin/env python3
"""Relay watcher for the v13 Colab G4 campaign. Runs on the DGX and needs only the stdlib.

For every node it creates the Colab session, uploads the bootstrap, keeps a kernel anchor
running so the runtime is not reclaimed as idle, polls the in-VM heartbeat, relays or recovers
the session, and stops it when the node finishes or its compute-unit budget is spent.

Compute units are accounted as elapsed session hours times the configured rate. The usable
budget is the cap minus the reserve; a node gets a graceful stop request shortly before its
share runs out and is stopped unconditionally when it does.

Only the real flags of google-colab-cli 0.8.0 are used:
  colab new -s NAME --gpu G4 [--high-mem]      colab status -s NAME
  colab upload -s NAME LOCAL REMOTE            colab download -s NAME REMOTE LOCAL
  colab exec -s NAME --timeout 0 -f FILE       colab stop -s NAME
  colab usage                                  colab sessions
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import os
import re
import signal
import subprocess
import sys
import tarfile
import tempfile
import time
import traceback
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

STATE_SCHEMA = "colab_g4_v13_watcher_state/1"
HEARTBEAT_SCHEMA = "colab_g4_v13_heartbeat/1"
HOLDOUT_TOKEN = "holdout_2024"
VALID_NODES = ("f1", "f2", "f3", "f4", "f5")
ALLOWED_PRIORITY_GPUS = ("G4", "H100")
GPU_HARDWARE_MAP: dict[str, str] = {
    "G4": "rtx_pro_6000",
    "H100": "h100_80gb",
}
DEFAULT_GPU_CCU_RATES: dict[str, float] = {
    "G4": 11.20,
    "H100": 18.05,
}
DEFAULT_GPU_NODE_WORKERS: dict[str, dict[str, int]] = {
    "G4": {"f1": 4, "f5": 8},
    "H100": {"f1": 3, "f5": 6},
}
REMOTE_BOOTSTRAP = "/content/colab_g4_bootstrap_v13.sh"
REMOTE_ENV = "/content/v13_node.env"
REMOTE_RCLONE_CONF = "/content/v13_rclone.conf"
REMOTE_STOP_REQUEST = "/content/v13_stop_request"
REMOTE_HEARTBEAT = "/content/work/state/heartbeat.json"
SYNC_MARKER = "_SYNC_OK.json"
LEASE_FILE = "_LEASE.json"
TERMINAL_PHASES = ("completed", "failed", "budget_exhausted", "stopped")
EXIT_CODES = {"completed": 0, "failed": 3, "budget_exhausted": 4, "stopped": 5, "interrupted": 6}
RELAY_REASONS = ("relay_timeout", "hard_relay", "lost")
FAILURE_REASONS = (
    "bootstrap_failed",
    "launcher_failed",
    "stale_heartbeat",
    "no_heartbeat",
    "fenced",
)
ARCHIVE_MTIME = 1_700_000_000
_EPS = 1e-9

ANCHOR_SOURCE = """# v13 anchor: keeps the Colab kernel busy while the bootstrap and campaign run.
import subprocess

proc = subprocess.Popen(
    ["bash", "/content/colab_g4_bootstrap_v13.sh", "anchor"],
    stdout=subprocess.PIPE,
    stderr=subprocess.STDOUT,
    text=True,
)
for line in proc.stdout:
    print(line, end="", flush=True)
code = proc.wait()
print(f"V13_ANCHOR exit={code}", flush=True)
if code == 0:
    # Terminal state with the results safely on Drive: release the VM if nobody did yet.
    try:
        from google.colab import runtime

        runtime.unassign()
    except Exception as exc:  # noqa: BLE001 - best effort, the watcher stops the session anyway
        print(f"V13_ANCHOR unassign skipped: {exc!r}", flush=True)
"""


# ---------------------------------------------------------------------------
# Parsing of the real CLI output formats
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SessionStatus:
    exists: bool
    hardware: str | None = None
    busy: bool | None = None
    raw: str = ""


@dataclass(frozen=True)
class UsageInfo:
    balance: float
    rate_hourly: float
    assignments: int


_STATUS_RE = re.compile(
    r"^\[(?P<name>[^\]]+)\] (?P<endpoint>\S+) \| Hardware: (?P<hw>[^|]+?) \| "
    r"Shape: (?P<shape>[^|]+?) \| Variant: (?P<variant>[^|]+?)(?: \| Status: (?P<status>.+))?$"
)
_BALANCE_RE = re.compile(r"^Current balance:\s*(-?[0-9.]+)\s*compute units", re.MULTILINE)
_RATE_RE = re.compile(r"^Usage rate:\s*(-?[0-9.]+)/hr", re.MULTILINE)
_ASSIGNMENTS_RE = re.compile(r"^Active assignments:\s*([0-9]+)", re.MULTILINE)


def parse_status_output(text: str, session: str) -> SessionStatus:
    """Parse ``colab status -s NAME``; the CLI exits 0 whether or not the session exists."""
    for line in text.splitlines():
        match = _STATUS_RE.match(line.strip())
        if match and match.group("name") == session:
            status = match.group("status")
            busy = None if status is None else status.strip().startswith("BUSY")
            return SessionStatus(True, match.group("hw").strip(), busy, line.strip())
    return SessionStatus(False, raw=text.strip())


def parse_sessions_output(text: str) -> list[tuple[str, str]]:
    """Return (name, hardware) for each line of ``colab sessions``; orphans are named '?'."""
    found = []
    for line in text.splitlines():
        match = _STATUS_RE.match(line.strip())
        if match:
            found.append((match.group("name"), match.group("hw").strip()))
    return found


def parse_usage_output(text: str) -> UsageInfo | None:
    balance = _BALANCE_RE.search(text)
    rate = _RATE_RE.search(text)
    assignments = _ASSIGNMENTS_RE.search(text)
    if not (balance and rate and assignments):
        return None
    try:
        return UsageInfo(float(balance.group(1)), float(rate.group(1)), int(assignments.group(1)))
    except ValueError:
        return None


# ---------------------------------------------------------------------------
# Compute-unit ledger
# ---------------------------------------------------------------------------


class CcuLedger:
    """Compute units spent = sum over sessions of (elapsed hours x per-session CCU rate)."""

    def __init__(
        self,
        rate: float,
        cap: float,
        reserve: float,
        budgets: dict[str, float],
        sessions: dict[str, list[dict[str, Any]]] | None = None,
    ) -> None:
        self.rate = float(rate)
        self.cap = float(cap)
        self.reserve = float(reserve)
        self.budgets = dict(budgets)
        self._sessions = sessions if sessions is not None else {n: [] for n in budgets}

    @property
    def usable(self) -> float:
        return self.cap - self.reserve

    def _session_rate(self, record: dict[str, Any]) -> float:
        raw = record.get("ccu_rate")
        return float(raw) if isinstance(raw, int | float) and raw > 0 else self.rate

    def sessions(self, node: str) -> list[dict[str, Any]]:
        return self._sessions[node]

    def open(self, node: str, epoch: float, **extra: Any) -> dict[str, Any]:
        if self.open_session(node) is not None:
            raise RuntimeError(f"node {node} already has an open session")
        raw_rate = extra.pop("ccu_rate", None)
        session_rate = (
            float(raw_rate) if isinstance(raw_rate, int | float) and raw_rate > 0 else self.rate
        )
        record = {
            "index": len(self._sessions[node]) + 1,
            "created_epoch": float(epoch),
            "closed_epoch": None,
            "close_reason": None,
            "ccu_rate": session_rate,
            **extra,
        }
        self._sessions[node].append(record)
        return record

    def close(self, node: str, epoch: float, reason: str, **extra: Any) -> dict[str, Any]:
        record = self.open_session(node)
        if record is None:
            raise RuntimeError(f"node {node} has no open session")
        record["closed_epoch"] = max(float(epoch), record["created_epoch"])
        record["close_reason"] = reason
        record.update(extra)
        return record

    def open_session(self, node: str) -> dict[str, Any] | None:
        for record in self._sessions[node]:
            if record["closed_epoch"] is None:
                return record
        return None

    def hours_node(self, node: str, now: float) -> float:
        total = 0.0
        for record in self._sessions[node]:
            end = record["closed_epoch"] if record["closed_epoch"] is not None else now
            total += max(0.0, end - record["created_epoch"]) / 3600.0
        return total

    def spent_node(self, node: str, now: float) -> float:
        total = 0.0
        for record in self._sessions[node]:
            end = record["closed_epoch"] if record["closed_epoch"] is not None else now
            hours = max(0.0, end - record["created_epoch"]) / 3600.0
            total += hours * self._session_rate(record)
        return total

    def spent_total(self, now: float) -> float:
        return sum(self.spent_node(node, now) for node in self._sessions)

    def active_count(self) -> int:
        return sum(1 for node in self._sessions if self.open_session(node) is not None)

    def active_rate(self, node: str) -> float:
        rec = self.open_session(node)
        return self._session_rate(rec) if rec is not None else self.rate

    def active_rate_total(self) -> float:
        total = 0.0
        for node in self._sessions:
            rec = self.open_session(node)
            if rec is not None:
                total += self._session_rate(rec)
        return total

    def hard_exceeded(self, now: float) -> bool:
        return self.spent_total(now) >= self.usable - _EPS

    def node_exhausted(self, node: str, now: float) -> bool:
        return self.spent_node(node, now) >= self.budgets[node] - _EPS

    def node_needs_graceful_stop(self, node: str, now: float, grace_hours: float) -> bool:
        rec = self.open_session(node)
        if rec is None:
            return False
        projected = self.spent_node(node, now) + self._session_rate(rec) * grace_hours
        return projected >= self.budgets[node] - _EPS

    def global_needs_graceful_stop(self, now: float, grace_hours: float) -> bool:
        projected = self.spent_total(now) + self.active_rate_total() * grace_hours
        return projected >= self.usable - _EPS

    def hours_affordable(self, node: str, now: float, rate: float | None = None) -> float:
        eff_rate = (
            float(rate) if isinstance(rate, int | float) and rate > 0 else self.active_rate(node)
        )
        node_left = self.budgets[node] - self.spent_node(node, now)
        global_left = self.usable - self.spent_total(now)
        return max(0.0, min(node_left, global_left)) / eff_rate


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

_SAFE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_SAFE_REMOTE = re.compile(r"^[A-Za-z0-9_-]+:[A-Za-z0-9._/ -]*$")
_SAFE_ENV_VALUE = re.compile(r"^[A-Za-z0-9._:/@%+=, -]*$")


@dataclass
class WatcherConfig:
    nodes: list[str]
    campaign_id: str
    drive_remote: str
    state_dir: Path
    ccu_rate: float
    ccu_cap: float = 2000.0
    ccu_reserve: float = 40.0
    node_budgets: dict[str, float] | None = None
    relay_hours: float = 22.5
    hard_relay_hours: float = 23.0
    max_session_hours: float = 23.5
    poll_seconds: float = 120.0
    stale_seconds: float = 900.0
    bootstrap_grace_seconds: float = 900.0
    max_prepare_seconds: float = 5400.0
    stop_grace_seconds: float = 1200.0
    budget_grace_hours: float = 0.4
    min_session_hours: float = 1.0
    max_failures: int = 2
    max_sessions_per_node: int = 8
    anchor_restart_seconds: float = 600.0
    usage_probe_seconds: float = 1800.0
    command_timeout_seconds: float = 180.0
    new_timeout_seconds: float = 900.0
    workers: int | None = None
    h100_workers: int | dict[str, int] | None = None
    hardware: str = "rtx_pro_6000"
    gpu: str = "G4"
    gpu_priority: list[str] | None = None
    node_gpu_priority: dict[str, list[str]] = field(default_factory=dict)
    gpu_ccu_rates: dict[str, float] = field(default_factory=dict)
    refine_ccu_rate_from_usage: bool = False
    high_mem: bool = False
    colab_bin: str = "colab"
    rclone_bin: str = "rclone"
    bootstrap_script: Path = Path(__file__).resolve().parent / "colab_g4_bootstrap_v13.sh"
    code_archive: str = ""
    data_remote_dir: str = "data/dataset_v13_launch"
    launcher_budget_margin: float | None = None
    session_prefix: str = ""
    extra_env: dict[str, str] = field(default_factory=dict)
    node_env: dict[str, dict[str, str]] = field(default_factory=dict)
    new_retry_seconds: float = 900.0
    max_active_sessions: int | None = None
    acquire_window: str | None = None
    acquire_timezone: str = "Europe/Madrid"
    dry_run: bool = False
    dry_run_complete_hours: float = 48.0
    dry_run_prepare_seconds: float = 1200.0
    fail_fast: bool = False

    def __post_init__(self) -> None:
        self.state_dir = Path(self.state_dir)
        self.bootstrap_script = Path(self.bootstrap_script)
        self.gpu = str(self.gpu).strip().upper()
        if self.gpu_priority is not None:
            self.gpu_priority = [
                str(g).strip().upper() for g in self.gpu_priority if str(g).strip()
            ]
        self.node_gpu_priority = {
            node: [str(g).strip().upper() for g in gpus if str(g).strip()]
            for node, gpus in self.node_gpu_priority.items()
        }
        self.gpu_ccu_rates = {
            str(g).strip().upper(): float(rate) for g, rate in self.gpu_ccu_rates.items()
        }
        if not self.code_archive:
            self.code_archive = f"code/{self.campaign_id}/repo.tar.gz"

    @property
    def usable(self) -> float:
        return self.ccu_cap - self.ccu_reserve

    def budgets(self) -> dict[str, float]:
        share = self.usable / max(1, len(self.nodes))
        given = self.node_budgets or {}
        return {node: float(given.get(node, share)) for node in self.nodes}

    def _is_4b_ladder_node(self, node: str) -> bool:
        extra = self.node_env.get(node, {}).get(
            "V13_LAUNCHER_EXTRA_ARGS", self.extra_env.get("V13_LAUNCHER_EXTRA_ARGS", "")
        )
        tokens = str(extra).split()
        for idx, tok in enumerate(tokens):
            if "XL_4B" in tok:
                return True
            if "SCALE_LADDER" in tok:
                prev = tokens[idx - 1] if idx > 0 else ""
                if prev != "--skip" and not tok.startswith("--skip="):
                    return True
        return False

    def gpu_priority_for(self, node: str) -> list[str]:
        if node in self.node_gpu_priority:
            return list(self.node_gpu_priority[node])
        base = list(self.gpu_priority) if self.gpu_priority is not None else [self.gpu]
        if self._is_4b_ladder_node(node):
            return [g for g in base if g == "G4"]
        return base

    def hardware_for(self, gpu: str) -> str:
        key = str(gpu).strip().upper()
        if key == self.gpu and self.hardware and self.hardware != GPU_HARDWARE_MAP.get(key):
            return self.hardware
        if key in GPU_HARDWARE_MAP:
            return GPU_HARDWARE_MAP[key]
        return self.hardware

    def ccu_rate_for(self, gpu: str) -> float:
        key = str(gpu).strip().upper()
        if key in self.gpu_ccu_rates:
            return float(self.gpu_ccu_rates[key])
        if key == self.gpu:
            return float(self.ccu_rate)
        if key in DEFAULT_GPU_CCU_RATES:
            return float(DEFAULT_GPU_CCU_RATES[key])
        return float(self.ccu_rate)

    def workers_for(self, node: str, gpu: str) -> int | None:
        key = str(gpu).strip().upper()
        node_vars = self.node_env.get(node, {})
        env_w_raw = node_vars.get("V13_WORKERS") or self.extra_env.get("V13_WORKERS")
        env_h100_raw = node_vars.get("V13_H100_WORKERS") or self.extra_env.get("V13_H100_WORKERS")
        if key == "H100":
            if isinstance(self.h100_workers, int):
                return self.h100_workers
            if isinstance(self.h100_workers, dict) and node in self.h100_workers:
                return int(self.h100_workers[node])
            if env_h100_raw:
                return int(env_h100_raw)
            default_h100 = DEFAULT_GPU_NODE_WORKERS["H100"].get(node)
            explicit_raw = int(env_w_raw) if env_w_raw else self.workers
            if default_h100 is not None:
                if explicit_raw is not None and explicit_raw < default_h100:
                    return int(explicit_raw)
                return default_h100
            if explicit_raw is not None:
                return max(1, int(explicit_raw) - 1) if int(explicit_raw) > 1 else 1
            return None
        if env_w_raw:
            return int(env_w_raw)
        if self.workers is not None:
            return int(self.workers)
        return DEFAULT_GPU_NODE_WORKERS.get(key, {}).get(node)

    def validate(self) -> None:
        if not self.nodes or len(set(self.nodes)) != len(self.nodes):
            raise ValueError("nodes must be a non-empty list of distinct node names")
        unknown = [n for n in self.nodes if n not in VALID_NODES]
        if unknown:
            raise ValueError(f"unknown node(s) {unknown}; valid: {', '.join(VALID_NODES)}")
        if self.gpu not in ALLOWED_PRIORITY_GPUS:
            raise ValueError(
                f"unsupported gpu {self.gpu!r}; allowed: {', '.join(ALLOWED_PRIORITY_GPUS)} "
                "(A100/L4/T4/CPU are strictly rejected)"
            )
        if self.gpu_priority is not None:
            if not self.gpu_priority or len(set(self.gpu_priority)) != len(self.gpu_priority):
                raise ValueError("gpu_priority must be a non-empty list of distinct GPU types")
            bad = [g for g in self.gpu_priority if g not in ALLOWED_PRIORITY_GPUS]
            if bad:
                raise ValueError(
                    f"disallowed GPU(s) in gpu_priority {bad}; "
                    f"allowed: {', '.join(ALLOWED_PRIORITY_GPUS)} (A100/L4/T4/CPU rejected)"
                )
        stray_prio = set(self.node_gpu_priority) - set(self.nodes)
        if stray_prio:
            raise ValueError(f"node_gpu_priority given for unknown node(s) {sorted(stray_prio)}")
        for node, gpus in self.node_gpu_priority.items():
            if not gpus or len(set(gpus)) != len(gpus):
                raise ValueError(f"node_gpu_priority for {node} must be non-empty distinct GPUs")
            bad = [g for g in gpus if g not in ALLOWED_PRIORITY_GPUS]
            if bad:
                raise ValueError(
                    f"disallowed GPU(s) {bad} in node_gpu_priority for {node}; "
                    f"allowed: {', '.join(ALLOWED_PRIORITY_GPUS)}"
                )
            if self._is_4b_ladder_node(node) and any(g != "G4" for g in gpus):
                raise ValueError(
                    f"node {node} runs the XL_4B / scale-ladder workload and is strictly G4-only"
                )
        for node in self.nodes:
            if not self.gpu_priority_for(node):
                raise ValueError(
                    f"node {node} has no allowed GPUs (XL_4B / scale-ladder requires G4)"
                )
        for gpu, rate in self.gpu_ccu_rates.items():
            if gpu not in ALLOWED_PRIORITY_GPUS:
                raise ValueError(
                    f"unsupported gpu {gpu!r} in gpu_ccu_rates; "
                    f"allowed: {', '.join(ALLOWED_PRIORITY_GPUS)}"
                )
            if not rate > 0:
                raise ValueError(f"gpu_ccu_rates[{gpu!r}] must be positive")
        if self.workers is not None and self.workers < 1:
            raise ValueError("workers must be at least 1")
        if isinstance(self.h100_workers, int):
            if self.h100_workers < 1:
                raise ValueError("h100_workers must be at least 1")
        elif isinstance(self.h100_workers, dict):
            stray_w = set(self.h100_workers) - set(self.nodes)
            if stray_w:
                raise ValueError(f"h100_workers given for unknown node(s) {sorted(stray_w)}")
            if any(int(v) < 1 for v in self.h100_workers.values()):
                raise ValueError("h100_workers values must be at least 1")
        if not _SAFE_ID.match(self.campaign_id) or HOLDOUT_TOKEN in self.campaign_id:
            raise ValueError("campaign_id must match [A-Za-z0-9][A-Za-z0-9._-]{0,63}")
        if not _SAFE_REMOTE.match(self.drive_remote) or HOLDOUT_TOKEN in self.drive_remote:
            raise ValueError("drive_remote must look like 'gdrive:folder'")
        for label, value in (
            ("code_archive", self.code_archive),
            ("data_remote_dir", self.data_remote_dir),
        ):
            if HOLDOUT_TOKEN in value or ".." in value or not _SAFE_ENV_VALUE.match(value):
                raise ValueError(f"{label} is not a safe relative remote path")
        if not self.ccu_rate > 0:
            raise ValueError("ccu_rate must be positive (read it from 'colab usage')")
        if self.ccu_reserve < 0 or self.ccu_cap <= self.ccu_reserve:
            raise ValueError("ccu_cap must be larger than the reserve and the reserve >= 0")
        max_rate = max(
            self.ccu_rate_for(g) for node in self.nodes for g in self.gpu_priority_for(node)
        )
        overshoot = 2.0 * max_rate * len(self.nodes) * self.poll_seconds / 3600.0
        if self.ccu_reserve < overshoot:
            raise ValueError(
                f"reserve {self.ccu_reserve:g} CCU is below twice the worst-case poll overshoot "
                f"({overshoot:.2f} CCU); raise the reserve or poll more often"
            )
        if not 0 < self.relay_hours < self.hard_relay_hours < self.max_session_hours <= 23.9:
            raise ValueError(
                "relay hours must satisfy 0 < relay_hours < hard_relay_hours < "
                "max_session_hours <= 23.9"
            )
        if self.poll_seconds <= 0 or self.stale_seconds < 2 * self.poll_seconds:
            raise ValueError("stale_seconds must be at least twice poll_seconds")
        budgets = self.budgets()
        stray = set(self.node_budgets or {}) - set(self.nodes)
        if stray:
            raise ValueError(f"node budget given for unknown node(s) {sorted(stray)}")
        if any(b <= 0 for b in budgets.values()) or sum(budgets.values()) > self.usable + 1e-6:
            raise ValueError("node budgets must be positive and add up to at most cap - reserve")
        if self.max_failures < 1 or self.max_sessions_per_node < 1:
            raise ValueError("max_failures and max_sessions_per_node must be at least 1")
        for key, value in self.extra_env.items():
            if not re.match(r"^V13_[A-Z0-9_]+$", key) or not _SAFE_ENV_VALUE.match(value):
                raise ValueError(f"extra env {key!r} is not a safe V13_* assignment")
        stray_env = set(self.node_env) - set(self.nodes)
        if stray_env:
            raise ValueError(f"node env given for unknown node(s) {sorted(stray_env)}")
        for node, pairs in self.node_env.items():
            for key, value in pairs.items():
                if not re.match(r"^V13_[A-Z0-9_]+$", key) or not _SAFE_ENV_VALUE.match(value):
                    raise ValueError(f"env {key!r} of node {node} is not a safe V13_* assignment")
        if self.session_prefix and not re.match(
            r"^[A-Za-z0-9][A-Za-z0-9-]{0,15}$", self.session_prefix
        ):
            raise ValueError("session_prefix must match [A-Za-z0-9][A-Za-z0-9-]{0,15}")
        if not math.isfinite(self.new_retry_seconds) or self.new_retry_seconds < 180:
            raise ValueError(
                "new_retry_seconds must be a finite number >= 180 (no rapid allocation retries)"
            )
        if self.max_active_sessions is not None and int(self.max_active_sessions) < 1:
            raise ValueError("max_active_sessions must be >= 1 when set")
        if self.acquire_window is not None:
            self._parsed_acquire_window()
            try:
                ZoneInfo(self.acquire_timezone)
            except (ZoneInfoNotFoundError, ValueError) as exc:
                raise ValueError(f"invalid acquire_timezone {self.acquire_timezone!r}") from exc

    def _parsed_acquire_window(self) -> tuple[int, int]:
        raw = str(self.acquire_window or "").strip()
        m = re.match(r"^(\d{2}):(\d{2})-(\d{2}):(\d{2})$", raw)
        if not m:
            raise ValueError(
                f"acquire_window must match HH:MM-HH:MM (e.g. '00:30-11:00'), got {raw!r}"
            )
        sh, sm, eh, em = (int(g) for g in m.groups())
        if not (0 <= sh < 24 and 0 <= sm < 60 and 0 <= eh < 24 and 0 <= em < 60):
            raise ValueError(f"acquire_window time out of range: {raw!r}")
        start_m = sh * 60 + sm
        end_m = eh * 60 + em
        if start_m == end_m:
            raise ValueError(f"acquire_window start and end must differ: {raw!r}")
        return start_m, end_m

    def in_acquire_window(self, now_epoch: float) -> bool:
        if self.acquire_window is None:
            return True
        start_m, end_m = self._parsed_acquire_window()
        local_dt = datetime.fromtimestamp(float(now_epoch), tz=ZoneInfo(self.acquire_timezone))
        cur_m = local_dt.hour * 60 + local_dt.minute
        if start_m < end_m:
            return start_m <= cur_m < end_m
        return cur_m >= start_m or cur_m < end_m


# ---------------------------------------------------------------------------
# Backends: the real executables and the dry-run simulation
# ---------------------------------------------------------------------------


@dataclass
class CommandResult:
    argv: list[str]
    returncode: int
    stdout: str = ""
    stderr: str = ""
    timed_out: bool = False

    @property
    def text(self) -> str:
        return f"{self.stdout}\n{self.stderr}"

    def last_line(self) -> str:
        lines = [line.strip() for line in self.text.splitlines() if line.strip()]
        return lines[-1][:300] if lines else f"exit {self.returncode}"


@dataclass(frozen=True)
class ProbeResult:
    kind: str  # ok | missing | session_lost | error
    heartbeat: dict[str, Any] | None = None
    detail: str = ""


def _utc(epoch: float) -> str:
    return datetime.fromtimestamp(epoch, tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _valid_heartbeat(value: Any) -> bool:
    return (
        isinstance(value, dict)
        and value.get("schema") == HEARTBEAT_SCHEMA
        and isinstance(value.get("epoch"), int | float)
        and isinstance(value.get("phase"), str)
    )


class ColabBackend:
    """Thin wrapper over the real colab and rclone executables."""

    def __init__(self, cfg: WatcherConfig) -> None:
        self.cfg = cfg
        self._env = dict(os.environ, NO_COLOR="1", TERM="dumb", COLUMNS="200")
        self._env.setdefault("COLAB_CLI_ASSIGN_RETRIES", "0")

    def _colab(self, *args: str) -> list[str]:
        return [self.cfg.colab_bin, *args]

    def _run(self, argv: list[str], timeout: float | None = None) -> CommandResult:
        limit = timeout if timeout is not None else self.cfg.command_timeout_seconds
        try:
            proc = subprocess.run(
                argv,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                errors="replace",
                timeout=limit,
                env=self._env,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            out = exc.stdout if isinstance(exc.stdout, str) else ""
            return CommandResult(argv, 124, out, f"timed out after {limit:g}s", timed_out=True)
        except OSError as exc:
            return CommandResult(argv, 127, "", f"{argv[0]}: {exc}")
        return CommandResult(argv, proc.returncode, proc.stdout, proc.stderr)

    def _session_missing(self, result: CommandResult, session: str) -> bool:
        return f"ession '{session}' not found" in result.text

    def new(self, session: str, gpu: str | None = None) -> CommandResult:
        target_gpu = (gpu or self.cfg.gpu).upper()
        argv = self._colab("new", "-s", session, "--gpu", target_gpu)
        if self.cfg.high_mem:
            argv.append("--high-mem")
        result = self._run(argv, timeout=self.cfg.new_timeout_seconds)
        if result.returncode == 0 and "Session READY" not in result.stdout:
            result.returncode = 1
        return result

    def status(self, session: str) -> SessionStatus | None:
        """Return the session status, or None when the CLI itself failed (unknown)."""
        result = self._run(self._colab("status", "-s", session))
        if result.returncode != 0:
            return None
        return parse_status_output(result.stdout, session)

    def stop(self, session: str) -> bool:
        result = self._run(self._colab("stop", "-s", session))
        done = "Session terminated" in result.stdout or self._session_missing(result, session)
        return result.returncode == 0 and done

    def upload(self, session: str, local: Path, remote: str) -> bool:
        result = self._run(self._colab("upload", "-s", session, str(local), remote))
        return result.returncode == 0

    def read_heartbeat(self, session: str) -> ProbeResult:
        tmp_root = self.cfg.state_dir / "tmp"
        tmp_root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=tmp_root) as tmp:
            local = Path(tmp) / "heartbeat.json"
            result = self._run(self._colab("download", "-s", session, REMOTE_HEARTBEAT, str(local)))
            if result.returncode == 0 and local.exists():
                try:
                    value = json.loads(local.read_text())
                except (OSError, ValueError) as exc:
                    return ProbeResult("error", detail=f"unreadable heartbeat: {exc}")
                if not _valid_heartbeat(value):
                    return ProbeResult("error", detail="heartbeat has an unknown schema")
                return ProbeResult("ok", value)
        if self._session_missing(result, session):
            return ProbeResult("session_lost", detail=result.last_line())
        if "not found" in result.text:
            return ProbeResult("missing", detail=result.last_line())
        return ProbeResult("error", detail=result.last_line())

    def start_anchor(self, session: str, anchor_file: Path, log_path: Path) -> Any:
        argv = self._colab("exec", "-s", session, "--timeout", "0", "-f", str(anchor_file))
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("ab") as log:
            log.write(f"--- anchor start {_utc(time.time())} ---\n".encode())
            log.flush()
            try:
                return subprocess.Popen(
                    argv,
                    stdin=subprocess.DEVNULL,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    env=self._env,
                )
            except OSError:
                return None

    def usage(self) -> UsageInfo | None:
        result = self._run(self._colab("usage"))
        return parse_usage_output(result.stdout) if result.returncode == 0 else None

    def sessions(self) -> list[tuple[str, str]] | None:
        result = self._run(self._colab("sessions"))
        return parse_sessions_output(result.stdout) if result.returncode == 0 else None

    def rclone_conf(self, remote_name: str) -> str:
        """Return the config section of one rclone remote. The text is a secret: never log it."""
        result = self._run([self.cfg.rclone_bin, "config", "show", remote_name])
        if result.returncode != 0 or not result.stdout.lstrip().startswith(f"[{remote_name}]"):
            raise RuntimeError(
                f"rclone remote '{remote_name}' is not configured; run "
                f"'rclone config create {remote_name} drive scope=drive.file' once"
            )
        return result.stdout

    def drive_json(self, relative: str) -> dict[str, Any] | None:
        result = self._run([self.cfg.rclone_bin, "cat", f"{self.cfg.drive_remote}/{relative}"])
        if result.returncode != 0:
            return None
        try:
            value = json.loads(result.stdout)
        except ValueError:
            return None
        return value if isinstance(value, dict) else None


class DryRunBackend(ColabBackend):
    """Prints the commands the real backend would run and simulates a healthy campaign."""

    def __init__(self, cfg: WatcherConfig, clock: Callable[[], float], out: Any) -> None:
        super().__init__(cfg)
        self._clock = clock
        self._out = out
        self._seen: set[str] = set()
        self._sessions: dict[str, dict[str, Any]] = {}
        self._trained_hours: dict[str, float] = {}

    def _announce(self, argv: list[str], note: str = "", once: str | None = None) -> None:
        if once is not None:
            if once in self._seen:
                return
            self._seen.add(once)
        suffix = f"   # {note}" if note else ""
        print(f"DRY-RUN: {' '.join(argv)}{suffix}", file=self._out, flush=True)

    def _trained_now(self, session: str) -> float:
        sim = self._sessions[session]
        if sim["anchor"] is None:
            return 0.0
        end = self._clock()
        if sim["stop"] is not None:
            end = min(end, sim["stop"] + 120.0)
        end = min(end, sim["created"] + self.cfg.relay_hours * 3600.0)
        return max(0.0, end - sim["created"] - self.cfg.dry_run_prepare_seconds) / 3600.0

    def new(self, session: str, gpu: str | None = None) -> CommandResult:
        target_gpu = (gpu or self.cfg.gpu).upper()
        argv = self._colab("new", "-s", session, "--gpu", target_gpu)
        if self.cfg.high_mem:
            argv.append("--high-mem")
        self._announce(argv)
        self._sessions[session] = {
            "created": self._clock(),
            "anchor": None,
            "stop": None,
            "gpu": target_gpu,
        }
        return CommandResult(argv, 0, "[colab] Session READY.")

    def status(self, session: str) -> SessionStatus | None:
        self._announce(self._colab("status", "-s", session), once=f"status:{session}")
        sim = self._sessions.get(session)
        return SessionStatus(sim is not None, sim["gpu"] if sim else self.cfg.gpu, False)

    def stop(self, session: str) -> bool:
        self._announce(self._colab("stop", "-s", session))
        if session in self._sessions:
            trained = self._trained_hours.get(session, 0.0) + self._trained_now(session)
            self._trained_hours[session] = trained
            del self._sessions[session]
        return True

    def upload(self, session: str, local: Path, remote: str) -> bool:
        self._announce(
            self._colab("upload", "-s", session, f"<{Path(local).name}>", remote),
            once=f"upload:{session}:{remote}",
        )
        if remote == REMOTE_STOP_REQUEST and session in self._sessions:
            self._sessions[session]["stop"] = self._clock()
        return True

    def read_heartbeat(self, session: str) -> ProbeResult:
        self._announce(
            self._colab("download", "-s", session, REMOTE_HEARTBEAT, "<tmp>/heartbeat.json"),
            note="repeated every poll",
            once=f"download:{session}",
        )
        sim = self._sessions.get(session)
        if sim is None:
            return ProbeResult("session_lost")
        if sim["anchor"] is None:
            return ProbeResult("missing")
        now = self._clock()
        age = now - sim["created"]
        heartbeat: dict[str, Any] = {
            "schema": HEARTBEAT_SCHEMA,
            "epoch": now,
            "phase": "preparing",
            "step": "simulated",
            "launcher_state": "none",
            "final_push_ok": False,
            "session_start_epoch": sim["created"],
        }
        if age >= self.cfg.dry_run_prepare_seconds:
            trained = self._trained_hours.get(session, 0.0) + self._trained_now(session)
            heartbeat.update(phase="running", launcher_state="running")
            if sim["stop"] is not None and now - sim["stop"] >= 120.0:
                heartbeat.update(phase="finished", launcher_state="stopped", final_push_ok=True)
            elif trained >= self.cfg.dry_run_complete_hours:
                heartbeat.update(phase="finished", launcher_state="completed", final_push_ok=True)
            elif age >= self.cfg.relay_hours * 3600.0:
                heartbeat.update(
                    phase="finished", launcher_state="relay_timeout", final_push_ok=True
                )
        return ProbeResult("ok", heartbeat)

    def start_anchor(self, session: str, anchor_file: Path, log_path: Path) -> Any:
        self._announce(
            self._colab("exec", "-s", session, "--timeout", "0", "-f", str(anchor_file)),
            note="kept running in the background",
            once=f"exec:{session}",
        )
        if session in self._sessions and self._sessions[session]["anchor"] is None:
            self._sessions[session]["anchor"] = self._clock()
        return None

    def usage(self) -> UsageInfo | None:
        self._announce(self._colab("usage"), once="usage")
        return None

    def sessions(self) -> list[tuple[str, str]] | None:
        self._announce(self._colab("sessions"), once="sessions")
        return [(name, sim["gpu"]) for name, sim in self._sessions.items()]

    def rclone_conf(self, remote_name: str) -> str:
        self._announce(
            [self.cfg.rclone_bin, "config", "show", remote_name],
            note="output is uploaded to the VM, never printed",
            once="rclone_conf",
        )
        return f"[{remote_name}]\ntype = drive\n"

    def drive_json(self, relative: str) -> dict[str, Any] | None:
        return None


# ---------------------------------------------------------------------------
# The watcher
# ---------------------------------------------------------------------------


def _new_node_state() -> dict[str, Any]:
    return {
        "phase": "pending",
        "relay_index": 0,
        "sessions": [],
        "failures": 0,
        "new_attempts": 0,
        "gpu_cursor": 0,
        "next_attempt_epoch": 0.0,
        "stop_request": None,
        "boot_ready": False,
        "anchor_started_epoch": None,
        "anchor_pid": None,
        "last_heartbeat": None,
        "last_heartbeat_ok_epoch": None,
        "last_error": "",
    }


def request_stop(state_dir: Path, nodes: list[str]) -> list[Path]:
    """Ask a running watcher to stop the given nodes gracefully and not to recreate them."""
    control = Path(state_dir) / "control"
    control.mkdir(parents=True, exist_ok=True)
    written = []
    for node in nodes:
        if node not in VALID_NODES:
            raise ValueError(f"unknown node {node!r}")
        path = control / f"stop_{node}"
        path.write_text(_utc(time.time()) + "\n")
        written.append(path)
    return written


class Watcher:
    def __init__(
        self,
        config: WatcherConfig,
        clock: Callable[[], float] | None = None,
        sleep: Callable[[float], None] | None = None,
        out: Any = None,
    ) -> None:
        config.validate()
        self.cfg = config
        self._out = out if out is not None else sys.stdout
        if config.dry_run and clock is None:
            self._sim_now = time.time()
            clock, sleep = self._sim_clock, self._sim_sleep
        self._clock = clock or time.time
        self._sleep = sleep or time.sleep
        self._anchors: dict[str, Any] = {}
        self._interrupted = False
        self._usage_probe_epoch: float | None = None
        self._usage_probe_active: int | None = None
        self._polls = 0
        self.state_path = config.state_dir / "watcher_state.json"
        self.events_path = config.state_dir / "events.jsonl"
        self.anchor_file = config.state_dir / "anchor" / "v13_anchor.py"
        if not config.dry_run:
            for sub in ("logs", "tmp", "control", "anchor"):
                (config.state_dir / sub).mkdir(parents=True, exist_ok=True)
            self.anchor_file.write_text(ANCHOR_SOURCE)
        self.state = self._load_state()
        self.ledger = CcuLedger(
            config.ccu_rate,
            config.ccu_cap,
            config.ccu_reserve,
            config.budgets(),
            sessions={n: self.state["nodes"][n]["sessions"] for n in config.nodes},
        )
        if config.dry_run:
            self.backend: ColabBackend = DryRunBackend(config, self._clock, self._out)
        else:
            self.backend = ColabBackend(config)
            self._reap_stale_anchors()

    # -- clock ---------------------------------------------------------------

    def _sim_clock(self) -> float:
        return self._sim_now

    def _sim_sleep(self, seconds: float) -> None:
        self._sim_now += seconds

    def now(self) -> float:
        return self._clock()

    # -- state and events ----------------------------------------------------

    def _load_state(self) -> dict[str, Any]:
        state: dict[str, Any] | None = None
        if not self.cfg.dry_run and self.state_path.exists():
            state = json.loads(self.state_path.read_text())
            if state.get("schema") != STATE_SCHEMA:
                raise RuntimeError(
                    f"{self.state_path} has an unknown schema; use a new --state-dir"
                )
            if state.get("campaign_id") != self.cfg.campaign_id:
                raise RuntimeError(
                    f"{self.state_path} belongs to campaign {state.get('campaign_id')!r}; "
                    "use a different --state-dir"
                )
        if state is None:
            state = {
                "schema": STATE_SCHEMA,
                "campaign_id": self.cfg.campaign_id,
                "created_epoch": self.now(),
                "usage": None,
                "usage_baseline": None,
                "live_gpu_ccu_rates": {},
                "next_global_new_epoch": 0.0,
                "new_cursor": 0,
                "nodes": {},
            }
        state.setdefault("live_gpu_ccu_rates", {})
        state.setdefault("next_global_new_epoch", 0.0)
        state.setdefault("new_cursor", 0)
        for node in self.cfg.nodes:
            merged = _new_node_state()
            merged.update(state["nodes"].get(node, {}))
            state["nodes"][node] = merged
        state["config"] = {
            "ccu_rate": self.cfg.ccu_rate,
            "ccu_cap": self.cfg.ccu_cap,
            "ccu_reserve": self.cfg.ccu_reserve,
            "budgets": self.cfg.budgets(),
            "drive_remote": self.cfg.drive_remote,
            "gpu_priority": self.cfg.gpu_priority or [self.cfg.gpu],
            "node_gpu_priority": {n: self.cfg.gpu_priority_for(n) for n in self.cfg.nodes},
            "gpu_ccu_rates": {g: self.cfg.ccu_rate_for(g) for g in ALLOWED_PRIORITY_GPUS},
        }
        return state

    def _save(self) -> None:
        if self.cfg.dry_run:
            return
        self.state["updated_epoch"] = self.now()
        tmp = self.state_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(self.state, indent=1, sort_keys=True))
        os.replace(tmp, self.state_path)

    def event(self, name: str, **fields: Any) -> None:
        now = self.now()
        record = {"epoch": now, "utc": _utc(now), "event": name, **fields}
        if not self.cfg.dry_run:
            with self.events_path.open("a") as fh:
                fh.write(json.dumps(record, sort_keys=True) + "\n")
        details = " ".join(f"{k}={v}" for k, v in fields.items())
        print(f"[{record['utc']}] {name} {details}".rstrip(), file=self._out, flush=True)

    # -- small helpers -------------------------------------------------------

    def session_name(self, node: str) -> str:
        return f"{self.cfg.session_prefix}{node}"

    def _stop_file(self, node: str) -> Path:
        return self.cfg.state_dir / "control" / f"stop_{node}"

    def _operator_stop(self, node: str) -> bool:
        return not self.cfg.dry_run and self._stop_file(node).exists()

    def all_terminal(self) -> bool:
        return all(self.state["nodes"][n]["phase"] in TERMINAL_PHASES for n in self.cfg.nodes)

    def exit_code(self) -> int:
        phases = {self.state["nodes"][n]["phase"] for n in self.cfg.nodes}
        for phase in ("failed", "budget_exhausted", "stopped"):
            if phase in phases:
                return EXIT_CODES[phase]
        return 0 if phases == {"completed"} else EXIT_CODES["interrupted"]

    # -- anchors -------------------------------------------------------------

    def _reap_stale_anchors(self) -> None:
        """Terminate anchor processes left behind by a previous watcher that was killed."""
        for node in self.cfg.nodes:
            pid = self.state["nodes"][node].get("anchor_pid")
            if not pid:
                continue
            try:
                cmdline = Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode()
            except OSError:
                cmdline = ""
            if str(self.anchor_file) in cmdline:
                try:
                    os.kill(pid, signal.SIGTERM)
                except OSError:
                    pass
            self.state["nodes"][node]["anchor_pid"] = None

    def _kill_anchor(self, node: str) -> None:
        proc = self._anchors.pop(node, None)
        self.state["nodes"][node]["anchor_pid"] = None
        if proc is None or proc.poll() is not None:
            return
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)

    def _anchor_alive(self, node: str) -> bool:
        proc = self._anchors.get(node)
        return proc is not None and proc.poll() is None

    def _start_anchor(self, node: str, ns: dict[str, Any], now: float) -> None:
        self._kill_anchor(node)
        log_path = self.cfg.state_dir / "logs" / f"{node}.anchor.r{ns['relay_index']}.log"
        proc = self.backend.start_anchor(self.session_name(node), self.anchor_file, log_path)
        ns["anchor_started_epoch"] = now
        if proc is not None:
            self._anchors[node] = proc
            ns["anchor_pid"] = proc.pid

    def close(self) -> None:
        """Terminate the local anchor processes. Remote sessions are left untouched."""
        for node in list(self._anchors):
            self._kill_anchor(node)
        self._save()

    # -- boot files ----------------------------------------------------------

    def _effective_ccu_rate(self, gpu: str) -> float:
        key = str(gpu).strip().upper()
        if self.cfg.refine_ccu_rate_from_usage:
            live = self.state.get("live_gpu_ccu_rates") or {}
            if key in live and isinstance(live[key], int | float) and live[key] > 0:
                return float(live[key])
        return self.cfg.ccu_rate_for(key)

    def _node_env(self, node: str, ns: dict[str, Any], session: dict[str, Any]) -> str:
        cfg = self.cfg
        gpu = str(session.get("gpu_type") or cfg.gpu).upper()
        hardware = str(session.get("hardware") or cfg.hardware_for(gpu))
        session_rate = self.ledger._session_rate(session)
        margin = cfg.launcher_budget_margin
        if margin is None:
            margin = 2.0 * session_rate
        values: dict[str, Any] = {
            "V13_NODE": node,
            "V13_CAMPAIGN_ID": cfg.campaign_id,
            "V13_RELAY_INDEX": ns["relay_index"],
            "V13_DRIVE_REMOTE": cfg.drive_remote,
            "V13_CODE_ARCHIVE": cfg.code_archive,
            "V13_DATA_REMOTE_DIR": cfg.data_remote_dir,
            "V13_HARDWARE": hardware,
            "V13_GPU_TYPE": gpu,
            "V13_ALLOWED_GPUS": ",".join(cfg.gpu_priority_for(node)),
            "V13_RELAY_HOURS": f"{cfg.relay_hours:g}",
            "V13_CCU_RATE": f"{session_rate:g}",
            "V13_CCU_BUDGET": f"{max(0.0, self.ledger.budgets[node] - margin):.2f}",
        }
        if not session.get("adopted"):
            values["V13_SESSION_START_EPOCH"] = int(session["created_epoch"])
        values.update(cfg.extra_env)
        values.update(cfg.node_env.get(node, {}))  # a node can host other families
        # Keep hardware identity and GPU-appropriate worker count aligned with actual VM silicon.
        values["V13_HARDWARE"] = hardware
        values["V13_GPU_TYPE"] = gpu
        values["V13_ALLOWED_GPUS"] = ",".join(cfg.gpu_priority_for(node))
        values["V13_CCU_RATE"] = f"{session_rate:g}"
        resolved_workers = cfg.workers_for(node, gpu)
        if resolved_workers is not None:
            values["V13_WORKERS"] = int(resolved_workers)
        return "".join(f"{key}={value}\n" for key, value in values.items())

    def _push_boot_files(self, node: str, ns: dict[str, Any], session: dict[str, Any]) -> bool:
        name = self.session_name(node)
        remote_name = self.cfg.drive_remote.split(":", 1)[0]
        tmp_root = self.cfg.state_dir / "tmp"
        if not self.cfg.dry_run:
            tmp_root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=None if self.cfg.dry_run else tmp_root) as tmp:
            env_path = Path(tmp) / "v13_node.env"
            env_path.write_text(self._node_env(node, ns, session))
            conf_path = Path(tmp) / "v13_rclone.conf"
            fd = os.open(conf_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, "w") as fh:
                fh.write(self.backend.rclone_conf(remote_name))
            uploads = (
                (self.cfg.bootstrap_script, REMOTE_BOOTSTRAP),
                (env_path, REMOTE_ENV),
                (conf_path, REMOTE_RCLONE_CONF),
            )
            for local, remote in uploads:
                if not self.backend.upload(name, local, remote):
                    self.event("upload_failed", node=node, remote=remote)
                    return False
        ns["boot_ready"] = True
        return True

    def _ensure_running_anchor(self, node: str, ns: dict[str, Any], now: float) -> None:
        session = self.ledger.open_session(node)
        if session is None or ns.get("stop_request"):
            return
        if not ns["boot_ready"] and not self._push_boot_files(node, ns, session):
            return
        if self._anchor_alive(node):
            return
        started = ns.get("anchor_started_epoch")
        seen = ns.get("last_heartbeat_ok_epoch")
        has_heartbeat = seen is not None and seen >= session["created_epoch"]
        wait = self.cfg.anchor_restart_seconds if has_heartbeat else 0.0
        if started is None or started < session["created_epoch"] or now - started >= wait:
            if started is not None and started >= session["created_epoch"] and has_heartbeat:
                self.event("anchor_restarted", node=node)
            self._start_anchor(node, ns, now)

    # -- session lifecycle ---------------------------------------------------

    def _close_session(
        self,
        node: str,
        ns: dict[str, Any],
        now: float,
        reason: str,
        *,
        stop_remote: bool,
        forced: bool = False,
    ) -> bool:
        """Stop the runtime, close the ledger entry and pick the next phase of the node.

        The ledger entry stays open (and keeps billing) until the stop is confirmed.
        """
        name = self.session_name(node)
        if stop_remote and not self.backend.stop(name):
            status = self.backend.status(name)
            if status is None or status.exists:
                ns["closing"] = {"reason": reason, "forced": forced}
                self.event("stop_failed", node=node, reason=reason)
                return False
        ns["closing"] = None
        self._kill_anchor(node)
        record = self.ledger.close(node, now, reason, forced=forced)
        hours = (record["closed_epoch"] - record["created_epoch"]) / 3600.0
        session_rate = self.ledger._session_rate(record)
        self.event(
            "session_closed",
            node=node,
            gpu=record.get("gpu_type", self.cfg.gpu),
            reason=reason,
            forced=forced,
            hours=round(hours, 3),
            ccu_rate=round(session_rate, 3),
            ccu=round(hours * session_rate, 2),
        )
        ns["stop_request"] = None
        ns["boot_ready"] = False
        ns["anchor_started_epoch"] = None
        if reason == "completed":
            ns["phase"] = "completed"
        elif reason == "budget":
            ns["phase"] = "budget_exhausted"
        elif reason == "operator":
            ns["phase"] = "stopped"
        elif reason == "wrong_hardware":
            ns["phase"] = "pending"
            allowed_gpus = self.cfg.gpu_priority_for(node)
            if len(allowed_gpus) > 1:
                ns["gpu_cursor"] = (int(ns.get("gpu_cursor", 0)) + 1) % len(allowed_gpus)
            delay = float(self.cfg.new_retry_seconds)
            ns["next_attempt_epoch"] = now + delay
            self.state["next_global_new_epoch"] = max(
                float(self.state.get("next_global_new_epoch", 0.0)), now + delay
            )
            self.event("wrong_hardware", node=node, detail=ns["last_error"], retry_in_s=int(delay))
        elif reason in FAILURE_REASONS:
            ns["failures"] += 1
            if ns["failures"] >= self.cfg.max_failures:
                ns["phase"] = "failed"
                self.event("node_failed", node=node, error=ns["last_error"])
            else:
                ns["phase"] = "pending"
                ns["next_attempt_epoch"] = now + min(1800.0, 120.0 * 2 ** (ns["failures"] - 1))
        else:
            ns["phase"] = "pending"
            ns["next_attempt_epoch"] = now
            self._maybe_start_session(node, ns, now)
        return True

    def _server_hardware(self, session: str) -> tuple[bool, str | None]:
        """Query server-reported hardware via ``colab sessions`` (never local ``colab status``).

        Returns ``(ok, hardware)`` where ``ok`` is False only when the CLI call itself failed.
        """
        listed = self.backend.sessions()
        if listed is None:
            return False, None
        for sname, hw in listed:
            if sname == session:
                return True, hw
        return True, None

    def _maybe_start_session(self, node: str, ns: dict[str, Any], now: float) -> None:
        cfg = self.cfg
        if self._operator_stop(node):
            ns["phase"] = "stopped"
            self.event("node_stopped", node=node)
            return
        if now < ns["next_attempt_epoch"]:
            return
        name = self.session_name(node)
        status = self.backend.status(name)
        if status is None:
            self.event("status_unavailable", node=node)
            return
        adopt = status.exists
        allowed_gpus = cfg.gpu_priority_for(node)
        if not adopt:
            if cfg.max_active_sessions is not None:
                active_now = sum(
                    1 for other in cfg.nodes if self.ledger.open_session(other) is not None
                )
                if active_now >= int(cfg.max_active_sessions):
                    return
            if not cfg.in_acquire_window(now):
                park_tag = f"{cfg.acquire_window}@{cfg.acquire_timezone}"
                if self.state.get("window_parked_notified") != park_tag:
                    self.state["window_parked_notified"] = park_tag
                    self.event(
                        "acquire_window_parked",
                        window=cfg.acquire_window,
                        tz=cfg.acquire_timezone,
                        max_active=cfg.max_active_sessions,
                    )
                return
            if self.state.get("window_parked_notified") is not None:
                self.state["window_parked_notified"] = None
            real_sessions = sum(
                1 for rec in ns["sessions"] if rec.get("close_reason") != "wrong_hardware"
            )
            if real_sessions >= cfg.max_sessions_per_node:
                ns["phase"] = "failed"
                ns["last_error"] = f"more than {cfg.max_sessions_per_node} sessions were needed"
                self.event("node_failed", node=node, error=ns["last_error"])
                return
            affordable_gpus = [
                g
                for g in allowed_gpus
                if self.ledger.hours_affordable(node, now, rate=self._effective_ccu_rate(g))
                >= cfg.min_session_hours
            ]
            if not affordable_gpus:
                min_rate = min(self._effective_ccu_rate(g) for g in allowed_gpus)
                affordable = self.ledger.hours_affordable(node, now, rate=min_rate)
                ns["phase"] = "budget_exhausted"
                self.event("budget_exhausted", node=node, affordable_hours=round(affordable, 2))
                return
            if now < float(self.state.get("next_global_new_epoch", 0.0)):
                return
            gpu_idx = int(ns.get("gpu_cursor", 0)) % len(affordable_gpus)
            requested_gpu = affordable_gpus[gpu_idx]
            self.state["next_global_new_epoch"] = now + float(cfg.new_retry_seconds)
            self.state["new_cursor"] = (cfg.nodes.index(node) + 1) % len(cfg.nodes)
            result = self.backend.new(name, gpu=requested_gpu)
            if result.returncode != 0:
                ns["new_attempts"] += 1
                next_idx = (gpu_idx + 1) % len(affordable_gpus)
                ns["gpu_cursor"] = next_idx
                # A refused G4/H100 is a capacity problem that clears without notice, but
                # accounts have been flagged for rapid retry loops: walk GPU priority cleanly
                # at a steady, slow pace (>= new_retry_seconds) and never in bursts.
                delay = float(cfg.new_retry_seconds)
                ns["next_attempt_epoch"] = now + delay
                ns["last_error"] = result.last_line()
                self.event(
                    "session_refused",
                    node=node,
                    gpu=requested_gpu,
                    next_gpu=affordable_gpus[next_idx],
                    attempt=ns["new_attempts"],
                    retry_in_s=int(delay),
                    detail=ns["last_error"],
                )
                # A failed or timed-out 'new' may still have left a runtime behind.
                check = self.backend.status(name)
                if check is None or not check.exists:
                    return
                adopt = True
            ns["new_attempts"] = 0
        # Verify true server-reported hardware via 'colab sessions' (not local 'colab status',
        # which caches the requested accelerator). Immediately release any auto-downgraded or
        # disallowed VM (A100/L4/T4/CPU, or H100 on a G4-only 4B ladder node) without uploading
        # credentials or burning node failure budget.
        ok, hw = self._server_hardware(name)
        if not ok:
            self.event("sessions_unavailable", node=node)
            return
        if hw is None:
            self.event("session_missing_after_create", node=node, session=name)
            return
        actual_gpu = hw.strip().upper()
        if actual_gpu not in allowed_gpus:
            stopped = self.backend.stop(name)
            if not adopt and len(allowed_gpus) > 1:
                ns["gpu_cursor"] = (int(ns.get("gpu_cursor", 0)) + 1) % len(allowed_gpus)
            delay = float(cfg.new_retry_seconds)
            ns["next_attempt_epoch"] = now + delay if stopped else now
            self.state["next_global_new_epoch"] = max(
                float(self.state.get("next_global_new_epoch", 0.0)), now + delay
            )
            expected_label = ",".join(allowed_gpus)
            ns["last_error"] = f"wrong hardware from Colab: got {hw}, allowed {expected_label}"
            self.event(
                "wrong_hardware",
                node=node,
                session=name,
                expected=expected_label,
                got=hw,
                stopped=stopped,
                retry_in_s=int(delay),
            )
            return
        ns["gpu_cursor"] = 0
        lease = self.backend.drive_json(f"runs/{cfg.campaign_id}/{node}/{LEASE_FILE}") or {}
        lease_index = lease.get("relay_index") if isinstance(lease.get("relay_index"), int) else 0
        if adopt:
            ns["relay_index"] = max(ns["relay_index"], lease_index, 1)
        else:
            ns["relay_index"] = max(ns["relay_index"], lease_index) + 1
        session_rate = self._effective_ccu_rate(actual_gpu)
        session_hw = cfg.hardware_for(actual_gpu)
        live_rates = self.state.get("live_gpu_ccu_rates") or {}
        rate_source = (
            "live_cache"
            if (cfg.refine_ccu_rate_from_usage and actual_gpu in live_rates)
            else "configured"
        )
        session = self.ledger.open(
            node,
            now,
            adopted=adopt,
            relay_index=ns["relay_index"],
            gpu_type=actual_gpu,
            hardware=session_hw,
            ccu_rate=session_rate,
            ccu_rate_source=rate_source,
        )
        if cfg.refine_ccu_rate_from_usage:
            self._probe_usage(now)
        ns.update(
            phase="bootstrapping",
            stop_request=None,
            boot_ready=False,
            anchor_started_epoch=None,
            last_heartbeat_ok_epoch=None,
            hb_epoch=None,
            hb_changed_epoch=None,
        )
        self.event(
            "session_adopted" if adopt else "session_created",
            node=node,
            session=name,
            gpu=actual_gpu,
            hardware=session_hw,
            ccu_rate=round(self.ledger._session_rate(session), 3),
            relay_index=ns["relay_index"],
        )
        self._ensure_running_anchor(node, ns, now)

    def _on_session_lost(self, node: str, ns: dict[str, Any], now: float) -> None:
        marker = self.backend.drive_json(f"runs/{self.cfg.campaign_id}/{node}/{SYNC_MARKER}")
        reason = "lost"
        if marker and marker.get("final") and marker.get("relay_index") == ns["relay_index"]:
            if marker.get("launcher_state") in ("completed", "relay_timeout"):
                reason = marker["launcher_state"]
        if reason != "completed" and ns.get("stop_request"):
            reason = ns["stop_request"]["reason"]
        if reason == "lost" and self._operator_stop(node):
            reason = "operator"
        self.event("session_lost", node=node, resolved_as=reason)
        self._close_session(node, ns, now, reason, stop_remote=False)

    def _on_heartbeat(
        self, node: str, ns: dict[str, Any], session: dict[str, Any], hb: dict[str, Any], now: float
    ) -> bool:
        """Act on a fresh heartbeat. Returns True when the node needs nothing else this poll."""
        keys = (
            "epoch", "phase", "step", "error", "launcher_state", "final_push_ok", "push_seq",
            "relay_index", "gpu_mem_used_mib", "gpu_util_pct", "disk_free_gib",
        )  # fmt: skip
        ns["last_heartbeat"] = {key: hb.get(key) for key in keys}
        ns["last_heartbeat_ok_epoch"] = now
        start = hb.get("session_start_epoch")
        if session.get("adopted") and isinstance(start, int | float):
            session["created_epoch"] = min(session["created_epoch"], float(start))
        phase = hb["phase"]
        if phase == "failed":
            ns["last_error"] = f"{hb.get('step', '?')}: {hb.get('error', '')}"[:500]
            reason = "wrong_hardware" if hb.get("step") == "gpu_check" else "bootstrap_failed"
            self._close_session(node, ns, now, reason, stop_remote=True)
            return True
        if phase == "fenced":
            ns["last_error"] = "superseded by a newer relay of this node"
            self._close_session(node, ns, now, "fenced", stop_remote=True)
            return True
        if phase == "finished":
            launcher_state = hb.get("launcher_state")
            stop_request = ns.get("stop_request")
            if launcher_state == "completed":
                reason = "completed"
            elif stop_request:
                reason = stop_request["reason"]
            elif launcher_state == "relay_timeout":
                reason = "relay_timeout"
            elif launcher_state == "budget_exhausted":
                reason = "budget"  # the launcher stopped on its own --ccu-budget
            else:
                reason = "launcher_failed"
                tail = [str(x) for x in (hb.get("log_tail") or [])][-3:]
                ns["last_error"] = f"launcher ended as {launcher_state!r}: {' | '.join(tail)}"[:500]
            self._close_session(node, ns, now, reason, stop_remote=True)
            return True
        new_phase = "bootstrapping" if phase == "preparing" else "running"
        age = now - session["created_epoch"]
        if phase == "preparing" and age > self.cfg.max_prepare_seconds:
            ns["last_error"] = (
                f"still preparing after {int(age // 60)} min (step {hb.get('step', '?')})"
            )
            self._close_session(node, ns, now, "bootstrap_failed", stop_remote=True, forced=True)
            return True
        if new_phase != ns["phase"]:
            self.event("node_phase", node=node, phase=new_phase, step=hb.get("step"))
        ns["phase"] = new_phase
        if new_phase == "running" and ns["failures"] and now - session["created_epoch"] >= 3600.0:
            ns["failures"] = 0
            self.event("failures_reset", node=node)
        return False

    def _heartbeat_overdue(
        self, node: str, ns: dict[str, Any], session: dict[str, Any], now: float
    ) -> bool:
        changed = ns.get("hb_changed_epoch")
        if changed is not None and changed >= session["created_epoch"]:
            if now - changed <= self.cfg.stale_seconds:
                return False
            ns["last_error"] = f"heartbeat frozen for {int(now - changed)} s"
            self._close_session(node, ns, now, "stale_heartbeat", stop_remote=True, forced=True)
            return True
        if now - session["created_epoch"] <= self.cfg.bootstrap_grace_seconds:
            return False
        ns["last_error"] = "no heartbeat after session start"
        self._close_session(node, ns, now, "no_heartbeat", stop_remote=True, forced=True)
        return True

    def _final_push_running(self, ns: dict[str, Any], now: float) -> bool:
        """True while the VM reports, with a live heartbeat, that its final push is under way.

        Stopping the session then would lose results, so the stop grace does not apply; the
        hard limits (session age and budget) still do.
        """
        heartbeat = ns.get("last_heartbeat") or {}
        changed = ns.get("hb_changed_epoch")
        alive = changed is not None and now - changed <= self.cfg.stale_seconds
        return heartbeat.get("phase") == "finalizing" and alive

    def _request_stop(self, node: str, ns: dict[str, Any], now: float, reason: str) -> None:
        tmp_root = None if self.cfg.dry_run else self.cfg.state_dir / "tmp"
        with tempfile.TemporaryDirectory(dir=tmp_root) as tmp:
            local = Path(tmp) / "v13_stop_request"
            local.write_text(f"{reason} {_utc(now)}\n")
            if not self.backend.upload(self.session_name(node), local, REMOTE_STOP_REQUEST):
                self.event("stop_request_failed", node=node, reason=reason)
                return
        ns["stop_request"] = {"reason": reason, "epoch": now}
        self.event("stop_requested", node=node, reason=reason)

    def _manage_stop(
        self, node: str, ns: dict[str, Any], session: dict[str, Any], now: float
    ) -> bool:
        cfg = self.cfg
        age = now - session["created_epoch"]
        stop_request = ns.get("stop_request")
        if stop_request is None:
            reason = None
            grace = cfg.budget_grace_hours
            if self._operator_stop(node):
                reason = "operator"
            elif self.ledger.node_needs_graceful_stop(
                node, now, grace
            ) or self.ledger.global_needs_graceful_stop(now, grace):
                reason = "budget"
            elif age >= cfg.hard_relay_hours * 3600.0:
                reason = "hard_relay"
            if reason is not None:
                self._request_stop(node, ns, now, reason)
        elif now - stop_request["epoch"] >= cfg.stop_grace_seconds and not self._final_push_running(
            ns, now
        ):
            self._close_session(
                node, ns, now, stop_request["reason"], stop_remote=True, forced=True
            )
            return True
        if age >= cfg.max_session_hours * 3600.0:
            pending = ns.get("stop_request")
            reason = pending["reason"] if pending else "hard_relay"
            self._close_session(node, ns, now, reason, stop_remote=True, forced=True)
            return True
        return False

    def _step_node(self, node: str, now: float) -> None:
        ns = self.state["nodes"][node]
        closing = ns.get("closing")
        if closing:
            self._close_session(
                node, ns, now, closing["reason"], stop_remote=True, forced=closing["forced"]
            )
            return
        if ns["phase"] in TERMINAL_PHASES:
            return
        session = self.ledger.open_session(node)
        if session is None:
            self._maybe_start_session(node, ns, now)
            return
        over_budget = self.ledger.hard_exceeded(now) or self.ledger.node_exhausted(node, now)
        if over_budget or self.state.get("real_cap_hit"):
            self._close_session(node, ns, now, "budget", stop_remote=True, forced=True)
            return
        name = self.session_name(node)
        probe = self.backend.read_heartbeat(name)
        if probe.kind != "ok":
            status = self.backend.status(name)
            if status is not None and not status.exists:
                self._on_session_lost(node, ns, now)
                return
        heartbeat = probe.heartbeat if probe.kind == "ok" else None
        if heartbeat is not None and heartbeat["epoch"] != ns.get("hb_epoch"):
            ns["hb_epoch"] = heartbeat["epoch"]
            ns["hb_changed_epoch"] = now
        changed = ns.get("hb_changed_epoch")
        fresh = (
            heartbeat is not None
            and changed is not None
            and changed >= session["created_epoch"]
            and now - changed <= self.cfg.stale_seconds
        )
        if fresh and heartbeat is not None:
            if self._on_heartbeat(node, ns, session, heartbeat, now):
                return
        elif self._heartbeat_overdue(node, ns, session, now):
            return
        if self._manage_stop(node, ns, session, now):
            return
        self._ensure_running_anchor(node, ns, now)

    # -- usage cross-check ---------------------------------------------------

    def _probe_usage(self, now: float) -> None:
        active = self.ledger.active_count()
        due = (
            self._usage_probe_epoch is None
            or now - self._usage_probe_epoch >= self.cfg.usage_probe_seconds
            or active != self._usage_probe_active
        )
        if not due:
            return
        self._usage_probe_epoch = now
        self._usage_probe_active = active
        usage = self.backend.usage()
        notes = self.state.setdefault("usage_notes", [])
        if usage is None:
            if "unavailable" not in notes and not self.cfg.dry_run:
                notes.append("unavailable")
                self.event("usage_unavailable")
            return
        baseline = self.state.get("usage_baseline")
        if baseline is None:
            baseline = {"epoch": now, "balance": usage.balance}
            self.state["usage_baseline"] = baseline
        real_spent = baseline["balance"] - usage.balance
        self.state["usage"] = {
            "epoch": now,
            "balance": usage.balance,
            "rate_hourly": usage.rate_hourly,
            "assignments": usage.assignments,
            "real_spent_since_baseline": real_spent,
        }
        if real_spent >= self.ledger.usable - _EPS and not self.state.get("real_cap_hit"):
            self.state["real_cap_hit"] = True
            self.event("ccu_real_cap", real_spent=round(real_spent, 2), usable=self.ledger.usable)
        if active > 0 and usage.assignments == active:
            if self.cfg.refine_ccu_rate_from_usage and usage.rate_hourly > 0:
                self._refine_active_rates_from_usage(usage.rate_hourly)
            expected_total = self.ledger.active_rate_total()
            measured = usage.rate_hourly / active
            note = f"rate:{usage.rate_hourly:.2f}/{expected_total:.2f}"
            if (
                abs(usage.rate_hourly - expected_total) > 0.05 * expected_total
                and note not in notes
            ):
                notes.append(note)
                self.event(
                    "ccu_rate_mismatch",
                    configured=round(expected_total / active, 3),
                    expected_total=round(expected_total, 3),
                    measured_total=round(usage.rate_hourly, 3),
                    measured_per_session=round(measured, 3),
                )
        elif usage.assignments > active and f"foreign:{usage.assignments}" not in notes:
            notes.append(f"foreign:{usage.assignments}")
            self.event("foreign_assignments", account=usage.assignments, watcher=active)

    def _refine_active_rates_from_usage(self, total_rate_hourly: float) -> None:
        """Refine open session CCU/h from live 'colab usage' when assignments match."""
        by_gpu: dict[str, list[tuple[str, dict[str, Any]]]] = {}
        for node in self.cfg.nodes:
            rec = self.ledger.open_session(node)
            if rec is not None:
                gpu = str(rec.get("gpu_type") or self.cfg.gpu).upper()
                by_gpu.setdefault(gpu, []).append((node, rec))
        if not by_gpu:
            return
        live_rates = self.state.setdefault("live_gpu_ccu_rates", {})
        target_gpu: str | None = None
        refined: float | None = None
        if len(by_gpu) == 1:
            target_gpu = next(iter(by_gpu))
            refined = total_rate_hourly / len(by_gpu[target_gpu])
        else:
            unrefined = [
                gpu
                for gpu, items in by_gpu.items()
                if all(rec.get("ccu_rate_source") == "configured" for _n, rec in items)
            ]
            if len(unrefined) == 1:
                target_gpu = unrefined[0]
                known_sum = sum(
                    self.ledger._session_rate(rec)
                    for gpu, items in by_gpu.items()
                    if gpu != target_gpu
                    for _n, rec in items
                )
                refined = (total_rate_hourly - known_sum) / len(by_gpu[target_gpu])
        if target_gpu is None or refined is None or refined <= 0:
            return
        refined_val = round(float(refined), 4)
        live_rates[target_gpu] = refined_val
        for node, rec in by_gpu[target_gpu]:
            old_rate = self.ledger._session_rate(rec)
            changed = abs(old_rate - refined_val) > 1e-4
            rec["ccu_rate"] = refined_val
            rec["ccu_rate_source"] = "colab_usage"
            if changed:
                self.event(
                    "ccu_rate_refined",
                    node=node,
                    gpu=target_gpu,
                    previous=round(old_rate, 3),
                    refined=refined_val,
                )

    # -- main loop -----------------------------------------------------------

    def preflight(self) -> None:
        """Fail before any compute unit is spent if the tools are not usable unattended."""
        if not self.cfg.bootstrap_script.is_file():
            raise RuntimeError(f"bootstrap script not found: {self.cfg.bootstrap_script}")
        listed = self.backend.sessions()
        if listed is None:
            raise RuntimeError(
                "'colab sessions' failed: authorise the CLI once with 'colab sessions' in a "
                "terminal (see the runbook) and check that the keyring is unlocked"
            )
        ours = {self.session_name(node) for node in self.cfg.nodes}
        foreign = [name for name, _hw in listed if name not in ours]
        if foreign:
            self.event("foreign_sessions", names=",".join(foreign))
        self.backend.rclone_conf(self.cfg.drive_remote.split(":", 1)[0])

    def step(self) -> None:
        now = self.now()
        self._polls += 1
        self._probe_usage(now)
        nodes = self.cfg.nodes
        cursor = int(self.state.get("new_cursor", 0)) % len(nodes)
        order = nodes[cursor:] + nodes[:cursor]
        for node in order:
            try:
                self._step_node(node, now)
            except Exception as exc:  # noqa: BLE001 - one node must not take the others down
                if self.cfg.fail_fast:
                    raise
                self.event("node_step_error", node=node, error=repr(exc)[:300])
                traceback.print_exc(file=sys.stderr)
        self._save()

    def run(self) -> int:
        self.preflight()
        try:
            while True:
                self.step()
                if self.all_terminal() or self._interrupted:
                    break
                self._sleep(self.cfg.poll_seconds)
        finally:
            self.close()
        print(format_summary(self.state, self.now()), file=self._out, flush=True)
        return self.exit_code()


def format_summary(state: dict[str, Any], now: float) -> str:
    """Human-readable table of nodes, sessions, hours and compute units."""
    config = state["config"]
    ledger = CcuLedger(
        config["ccu_rate"],
        config["ccu_cap"],
        config["ccu_reserve"],
        config["budgets"],
        sessions={n: state["nodes"][n]["sessions"] for n in config["budgets"]},
    )
    lines = [
        f"campaign {state['campaign_id']}  rate {config['ccu_rate']:g} CCU/h  "
        f"cap {config['ccu_cap']:g} CCU  reserve {config['ccu_reserve']:g} CCU",
        f"{'node':<5} {'phase':<17} {'relay':>5} {'sess':>4} {'hours':>8} {'CCU':>9} "
        f"{'budget':>9}  last heartbeat / error",
    ]
    for node in config["budgets"]:
        ns = state["nodes"][node]
        hb = ns.get("last_heartbeat") or {}
        last_gpu = ns["sessions"][-1].get("gpu_type", "") if ns["sessions"] else ""
        gpu_tag = f"({last_gpu}) " if last_gpu else ""
        last = f"{gpu_tag}{hb.get('phase', '-')}/{hb.get('launcher_state', '-')}"
        if ns.get("last_error"):
            last += f"  [{ns['last_error'][:80]}]"
        lines.append(
            f"{node:<5} {ns['phase']:<17} {ns['relay_index']:>5} {len(ns['sessions']):>4} "
            f"{ledger.hours_node(node, now):>8.2f} {ledger.spent_node(node, now):>9.2f} "
            f"{config['budgets'][node]:>9.2f}  {last}"
        )
    total = ledger.spent_total(now)
    lines.append(
        f"TOTAL CCU {total:.2f} of {ledger.usable:.2f} usable "
        f"({ledger.cap:g} cap - {ledger.reserve:g} reserve); remaining {ledger.usable - total:.2f}"
    )
    usage = state.get("usage")
    if usage:
        lines.append(
            f"colab usage: balance {usage['balance']:.2f} CCU, rate {usage['rate_hourly']:.2f}/h, "
            f"{usage['assignments']} assignment(s), "
            f"real spend since start {usage['real_spent_since_baseline']:.2f} CCU"
        )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Code archive and data manifest
# ---------------------------------------------------------------------------


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def pack_code(repo: Path, out_dir: Path, campaign_id: str) -> dict[str, Any]:
    """Pack the work tree (tracked plus untracked, not ignored) into a deterministic tar.gz.

    The branch is not on GitHub, so the repository travels as a file. Paths whose name
    contains the holdout token are never opened and never shipped.
    """
    repo = Path(repo).resolve()
    if not _SAFE_ID.match(campaign_id):
        raise ValueError("campaign_id must match [A-Za-z0-9][A-Za-z0-9._-]{0,63}")
    listed: set[str] = set()
    for extra in ((), ("-o", "--exclude-standard")):
        out = subprocess.run(
            ["git", "-C", str(repo), "ls-files", "-z", *extra],
            check=True,
            capture_output=True,
        ).stdout
        listed.update(p for p in out.decode("utf-8", "surrogateescape").split("\0") if p)
    excluded = sorted(p for p in listed if HOLDOUT_TOKEN in p)
    names = sorted(p for p in listed if HOLDOUT_TOKEN not in p)
    target_dir = Path(out_dir) / campaign_id
    target_dir.mkdir(parents=True, exist_ok=True)
    archive = target_dir / "repo.tar.gz"
    tmp = archive.with_suffix(".gz.tmp")
    files = 0
    total = 0
    with tmp.open("wb") as raw:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0, compresslevel=6) as gz:
            with tarfile.open(fileobj=gz, mode="w", format=tarfile.PAX_FORMAT) as tar:
                for name in names:
                    path = repo / name
                    if path.is_symlink():
                        info = tarfile.TarInfo(f"repo/{name}")
                        info.type = tarfile.SYMTYPE
                        info.linkname = os.readlink(path)
                        info.mode = 0o777
                    elif path.is_file():
                        info = tarfile.TarInfo(f"repo/{name}")
                        info.size = path.stat().st_size
                        info.mode = 0o755 if os.access(path, os.X_OK) else 0o644
                    else:
                        continue  # deleted in the work tree, or a submodule
                    info.mtime = ARCHIVE_MTIME
                    info.uid = info.gid = 0
                    info.uname = info.gname = ""
                    if info.isfile():
                        with path.open("rb") as fh:
                            tar.addfile(info, fh)
                        total += info.size
                    else:
                        tar.addfile(info)
                    files += 1
    os.replace(tmp, archive)
    digest = _sha256_file(archive)
    (target_dir / "repo.tar.gz.sha256").write_text(f"{digest}  repo.tar.gz\n")
    return {
        "archive": str(archive),
        "sha256": digest,
        "files": files,
        "bytes": total,
        "archive_bytes": archive.stat().st_size,
        "excluded_holdout": len(excluded),
    }


def build_data_manifest(
    data_root: Path, out_path: Path, include: list[str] | None = None
) -> dict[str, Any]:
    """Write a 'sha256sum -c' compatible manifest of the files under the data root.

    The manifest is the list of what travels to Colab: the bootstrap downloads exactly these
    files and verifies each one. A sibling '<name>.files' lists the paths alone, for
    'rclone copy --files-from-raw'. With include, only those sub-paths of the root are walked.
    Fails closed, without opening anything, if any name contains the holdout token.
    """
    root = Path(data_root).resolve()
    if not root.is_dir():
        raise ValueError(f"data root is not a directory: {root}")
    starts = [root]
    if include:
        starts = []
        for item in include:
            path = root / item
            if HOLDOUT_TOKEN in item or ".." in Path(item).parts or not path.exists():
                raise ValueError(f"cannot include {item!r}: not a safe, existing path under {root}")
            starts.append(path)
    files: list[str] = []
    stack = [p for p in starts if p.is_dir()]
    files.extend(os.path.relpath(p, root) for p in starts if p.is_file())
    while stack:
        current = stack.pop()
        with os.scandir(current) as entries:
            for entry in entries:
                relative = os.path.relpath(entry.path, root)
                if HOLDOUT_TOKEN in entry.name or HOLDOUT_TOKEN in os.path.realpath(entry.path):
                    raise ValueError(
                        f"refusing to build the manifest: a name under the data root contains "
                        f"'{HOLDOUT_TOKEN}' ({relative}); training data must not include it"
                    )
                if entry.is_dir(follow_symlinks=False):
                    stack.append(Path(entry.path))
                elif entry.is_file(follow_symlinks=True):
                    files.append(relative)
    files.sort()
    total = 0
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(out_path.name + ".tmp")
    with tmp.open("w") as fh:
        for relative in files:
            path = root / relative
            total += path.stat().st_size
            fh.write(f"{_sha256_file(path)}  {relative}\n")
    os.replace(tmp, out_path)
    files_list = out_path.with_suffix(".files")
    files_list.write_text("".join(f"{relative}\n" for relative in files))
    return {
        "manifest": str(out_path),
        "files_list": str(files_list),
        "files": len(files),
        "bytes": total,
        "sha256": _sha256_file(out_path),
    }


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------


def _default_state_dir(campaign_id: str) -> Path:
    return Path.home() / ".local" / "state" / "mars-titan" / "colab_g4_v13" / campaign_id


def _parse_pairs(items: list[str] | None, cast: Callable[[str], Any]) -> dict[str, Any]:
    pairs: dict[str, Any] = {}
    for item in items or []:
        key, sep, value = item.partition("=")
        if not sep:
            raise SystemExit(f"expected KEY=VALUE, got {item!r}")
        pairs[key] = cast(value)
    return pairs


def _parse_node_pairs(items: list[str] | None) -> dict[str, dict[str, str]]:
    pairs: dict[str, dict[str, str]] = {}
    for item in items or []:
        node, sep, rest = item.partition(":")
        key, eq, value = rest.partition("=")
        if not sep or not eq or not node or not key:
            raise SystemExit(f"expected NODE:V13_KEY=VALUE, got {item!r}")
        pairs.setdefault(node, {})[key] = value
    return pairs


def _parse_gpu_list(raw: str) -> list[str]:
    gpus = [tok.strip().upper() for tok in raw.split(",") if tok.strip()]
    if not gpus:
        raise SystemExit(f"expected comma-separated GPU list, got {raw!r}")
    return gpus


def _parse_node_gpu_priority(items: list[str] | None) -> dict[str, list[str]]:
    result: dict[str, list[str]] = {}
    for item in items or []:
        node, sep, raw = item.partition("=")
        if not sep or not node.strip() or not raw.strip():
            raise SystemExit(f"expected NODE=GPU1,GPU2, got {item!r}")
        result[node.strip()] = _parse_gpu_list(raw)
    return result


def _parse_h100_workers(raw: str | None) -> int | dict[str, int] | None:
    if raw is None or not str(raw).strip():
        return None
    text = str(raw).strip()
    if "=" not in text:
        try:
            return int(text)
        except ValueError as exc:
            raise SystemExit(
                f"expected integer or NODE=N,... for --h100-workers, got {raw!r}"
            ) from exc
    mapping: dict[str, int] = {}
    for part in text.split(","):
        if not part.strip():
            continue
        node, sep, val = part.partition("=")
        if not sep or not node.strip():
            raise SystemExit(f"expected NODE=N in --h100-workers, got {part!r}")
        try:
            mapping[node.strip()] = int(val.strip())
        except ValueError as exc:
            raise SystemExit(
                f"expected integer worker count in --h100-workers, got {part!r}"
            ) from exc
    if not mapping:
        raise SystemExit(f"empty --h100-workers specification: {raw!r}")
    return mapping


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="create, watch, relay and stop the Colab G4/H100 nodes")
    run.add_argument("--nodes", default=",".join(VALID_NODES), help="comma separated node names")
    run.add_argument("--campaign-id", required=True)
    run.add_argument("--ccu-rate", type=float, required=True, help="CCU per hour of one G4 session")
    run.add_argument("--ccu-cap", type=float, default=2000.0)
    run.add_argument("--ccu-reserve", type=float, default=40.0)
    run.add_argument("--node-budget", action="append", metavar="NODE=CCU")
    run.add_argument("--drive-remote", default="gdrive:mars-titan-v13")
    run.add_argument("--state-dir", type=Path)
    run.add_argument("--relay-hours", type=float, default=22.5)
    run.add_argument("--hard-relay-hours", type=float, default=23.0)
    run.add_argument("--max-session-hours", type=float, default=23.5)
    run.add_argument("--poll-seconds", type=float, default=120.0)
    run.add_argument("--workers", type=int)
    run.add_argument(
        "--h100-workers",
        default=None,
        help="workers on H100 fallback: integer or NODE=N,... (defaults: f1=3, f5=6)",
    )
    run.add_argument("--gpu", default="G4")
    run.add_argument(
        "--gpu-priority",
        default=None,
        help=(
            "comma-separated GPU priority list (e.g. G4,H100; default: --gpu; "
            "A100/L4/T4/CPU rejected)"
        ),
    )
    run.add_argument(
        "--node-gpu-priority",
        action="append",
        metavar="NODE=GPU1,GPU2",
        help="per-node GPU priority override (e.g. f3=G4 to keep XL_4B ladder strictly G4-only)",
    )
    run.add_argument(
        "--gpu-ccu-rate",
        action="append",
        metavar="GPU=RATE",
        help="per-GPU CCU/h rate override (defaults: G4=--ccu-rate, H100=18.05)",
    )
    run.add_argument(
        "--refine-ccu-rate-from-usage",
        action="store_true",
        help=(
            "refine active session CCU/h from live 'colab usage' hourly rate when assignments match"
        ),
    )
    run.add_argument("--high-mem", action="store_true")
    run.add_argument("--colab-bin", default="colab")
    run.add_argument("--rclone-bin", default="rclone")
    run.add_argument("--bootstrap-script", type=Path)
    run.add_argument("--code-archive", default="")
    run.add_argument("--data-remote-dir", default="data/dataset_v13_launch")
    run.add_argument("--max-prepare-minutes", type=float, default=90.0)
    run.add_argument("--max-failures", type=int, default=2)
    run.add_argument("--max-sessions-per-node", type=int, default=8)
    run.add_argument("--set-env", action="append", metavar="V13_KEY=VALUE")
    run.add_argument(
        "--set-node-env",
        action="append",
        metavar="NODE:V13_KEY=VALUE",
        help="like --set-env for one node only (wins over --set-env)",
    )
    run.add_argument("--session-prefix", default="", help="Colab session name = prefix + node")
    run.add_argument(
        "--new-retry-seconds",
        type=float,
        default=900.0,
        help="pause after a refused allocation (steady pace; never below 180)",
    )
    run.add_argument(
        "--max-active-sessions",
        type=int,
        default=None,
        help="maximum number of concurrent active Colab sessions to acquire",
    )
    run.add_argument(
        "--acquire-window",
        default=None,
        help="daily local window HH:MM-HH:MM for requesting new sessions (e.g. 00:30-11:00); "
        "active sessions continue running and syncing outside the window",
    )
    run.add_argument(
        "--acquire-timezone",
        default="Europe/Madrid",
        help="IANA timezone for --acquire-window (default: Europe/Madrid)",
    )
    run.add_argument("--dry-run", action="store_true")
    run.add_argument("--dry-run-complete-hours", type=float, default=48.0)
    run.add_argument("--fail-fast", action="store_true")

    status = sub.add_parser("status", help="print the node table and the CCU ledger")
    status.add_argument("--state-dir", type=Path, required=True)

    stop = sub.add_parser("stop", help="ask the running watcher to stop nodes gracefully")
    stop.add_argument("--state-dir", type=Path, required=True)
    stop.add_argument("--nodes", default=",".join(VALID_NODES))

    pack = sub.add_parser("pack-code", help="pack the work tree into code/<campaign>/repo.tar.gz")
    pack.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    pack.add_argument("--out", type=Path, required=True)
    pack.add_argument("--campaign-id", required=True)

    manifest = sub.add_parser("data-manifest", help="write MANIFEST.sha256 for a data root")
    manifest.add_argument("--data-root", type=Path, required=True)
    manifest.add_argument("--out", type=Path, required=True)
    manifest.add_argument(
        "--include", action="append", metavar="SUBPATH", help="ship only these sub-paths"
    )
    return parser


def _raise_interrupt(_signum: int, _frame: Any) -> None:
    raise KeyboardInterrupt


def _command_run(args: argparse.Namespace) -> int:
    kwargs: dict[str, Any] = {}
    if args.bootstrap_script:
        kwargs["bootstrap_script"] = args.bootstrap_script
    config = WatcherConfig(
        nodes=[n for n in args.nodes.split(",") if n],
        campaign_id=args.campaign_id,
        drive_remote=args.drive_remote,
        state_dir=args.state_dir or _default_state_dir(args.campaign_id),
        ccu_rate=args.ccu_rate,
        ccu_cap=args.ccu_cap,
        ccu_reserve=args.ccu_reserve,
        node_budgets=_parse_pairs(args.node_budget, float) or None,
        relay_hours=args.relay_hours,
        hard_relay_hours=args.hard_relay_hours,
        max_session_hours=args.max_session_hours,
        poll_seconds=args.poll_seconds,
        workers=args.workers,
        h100_workers=_parse_h100_workers(args.h100_workers),
        gpu=args.gpu,
        gpu_priority=_parse_gpu_list(args.gpu_priority) if args.gpu_priority else None,
        node_gpu_priority=_parse_node_gpu_priority(args.node_gpu_priority),
        gpu_ccu_rates={
            k.strip().upper(): v for k, v in _parse_pairs(args.gpu_ccu_rate, float).items()
        },
        refine_ccu_rate_from_usage=args.refine_ccu_rate_from_usage,
        high_mem=args.high_mem,
        colab_bin=args.colab_bin,
        rclone_bin=args.rclone_bin,
        code_archive=args.code_archive,
        data_remote_dir=args.data_remote_dir,
        max_prepare_seconds=args.max_prepare_minutes * 60.0,
        max_failures=args.max_failures,
        max_sessions_per_node=args.max_sessions_per_node,
        extra_env=_parse_pairs(args.set_env, str),
        node_env=_parse_node_pairs(args.set_node_env),
        session_prefix=args.session_prefix,
        new_retry_seconds=args.new_retry_seconds,
        max_active_sessions=args.max_active_sessions,
        acquire_window=args.acquire_window,
        acquire_timezone=args.acquire_timezone,
        dry_run=args.dry_run,
        dry_run_complete_hours=args.dry_run_complete_hours,
        fail_fast=args.fail_fast,
        **kwargs,
    )
    try:
        watcher = Watcher(config)
    except (ValueError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    signal.signal(signal.SIGTERM, _raise_interrupt)
    try:
        return watcher.run()
    except RuntimeError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        watcher.close()
        open_nodes = [n for n in config.nodes if watcher.ledger.open_session(n) is not None]
        print(format_summary(watcher.state, watcher.now()))
        if open_nodes:
            print(
                "watcher interrupted: sessions still RUNNING AND BILLING for "
                f"{', '.join(open_nodes)}. Restart the watcher with the same --state-dir to keep "
                "relaying, or stop them with 'colab stop -s <node>'.",
                file=sys.stderr,
            )
        return EXIT_CODES["interrupted"]


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.command == "run":
        return _command_run(args)
    if args.command == "status":
        path = args.state_dir / "watcher_state.json"
        if not path.exists():
            print(f"error: no watcher state at {path}", file=sys.stderr)
            return 2
        print(format_summary(json.loads(path.read_text()), time.time()))
        return 0
    if args.command == "stop":
        for path in request_stop(args.state_dir, [n for n in args.nodes.split(",") if n]):
            print(f"stop requested: {path}")
        print("the running watcher stops these nodes at its next poll and will not recreate them")
        return 0
    if args.command == "pack-code":
        print(json.dumps(pack_code(args.repo, args.out, args.campaign_id), indent=1))
        return 0
    if args.command == "data-manifest":
        try:
            info = build_data_manifest(args.data_root, args.out, args.include)
        except ValueError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        print(json.dumps(info, indent=1))
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())

"""CPU-only tests for the Colab G4 v13 operations tooling.

Covers the relay watcher (driven end to end against a fake `colab` executable that mimics the
real google-colab-cli 0.8.0 output formats), the in-VM bootstrap script (driven with the real
rclone binary on a local alias remote plus fake nvidia-smi/uv/MPS binaries) and the notebook
generator. Nothing here creates Colab sessions, authenticates or touches the GPU.
"""

from __future__ import annotations

import gzip
import importlib.util
import json
import os
import shutil
import stat
import subprocess
import sys
import tarfile
import time
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
WATCHER_PATH = REPO_ROOT / "scripts" / "colab_g4_relay_watcher_v13.py"
BOOTSTRAP_PATH = REPO_ROOT / "scripts" / "colab_g4_bootstrap_v13.sh"
NOTEBOOK_GEN_PATH = REPO_ROOT / "scripts" / "make_colab_g4_notebooks_v13.py"
NOTEBOOK_DIR = REPO_ROOT / "notebooks"
RUNBOOK_PATH = REPO_ROOT / "docs" / "research" / "colab_g4_v13_runbook.md"

FAMILIES = {
    "f1": "f1_titans",
    "f2": "f2_holografico",
    "f3": "f3_mmarrs_v12",
    "f4": "f4_cognitivo",
    "f5": "f5_apex_3mem_omni",
}
FAKE_SECRET = "FAKE-RCLONE-SECRET-TOKEN-0123456789"
T0 = 1_796_000_000.0  # fixed fake epoch, 2026-11-29


def _load(path: Path, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def watcher_mod() -> Any:
    return _load(WATCHER_PATH, "colab_g4_relay_watcher_v13")


@pytest.fixture(scope="module")
def notebook_mod() -> Any:
    return _load(NOTEBOOK_GEN_PATH, "make_colab_g4_notebooks_v13")


# ---------------------------------------------------------------------------
# Fake colab / rclone executables
# ---------------------------------------------------------------------------

FAKE_COLAB = r"""
import json, os, sys, time
from pathlib import Path

ROOT = Path(os.environ["FAKE_COLAB_DIR"])
HEARTBEAT = "/content/work/state/heartbeat.json"
STOP_REQUEST = "/content/v13_stop_request"


def load(name, default):
    path = ROOT / name
    return json.loads(path.read_text()) if path.exists() else default


def save(name, value):
    tmp = ROOT / (name + ".tmp")
    tmp.write_text(json.dumps(value))
    tmp.replace(ROOT / name)


def now():
    return float((ROOT / "clock").read_text())


def opt(args, flag):
    return args[args.index(flag) + 1] if flag in args else None


def plan_for(scenario, name, incarnation):
    node = scenario.get("nodes", {}).get(name, {})
    plans = node.get("incarnations", [])
    if incarnation - 1 < len(plans):
        return plans[incarnation - 1]
    return scenario.get("default", {"prepare_s": 600, "outcome": "completed", "run_s": 3600})


def lost(session, plan, t):
    return plan["outcome"] == "crash" and session.get("anchor_started") is not None and (
        t - session["anchor_started"] >= plan.get("crash_s", 1800)
    )


def heartbeat(name, session, plan, t):
    started = session.get("anchor_started")
    if started is None:
        return None
    age = t - started
    prepare_s = plan.get("prepare_s", 600)
    run_s = plan.get("run_s", 3600)
    outcome = plan["outcome"]
    hb = {
        "schema": "colab_g4_v13_heartbeat/1", "node": name, "campaign_id": "fake",
        "relay_index": session["incarnation"], "epoch": t, "phase": "preparing", "step": "data",
        "error": "", "launcher_state": "none", "launcher_alive": False,
        "launcher_exit_code": None, "stop_requested": session.get("stop_requested") is not None,
        "push_seq": 0, "push_last_ok_epoch": None, "final_push_ok": False,
        "gpu_mem_used_mib": 0, "gpu_mem_total_mib": 97887, "gpu_util_pct": 0,
        "disk_free_gib": 200.0, "log_tail": [],
    }
    if outcome == "bootstrap_failed" and age >= prepare_s:
        hb.update(
            phase="failed",
            step=plan.get("fail_step", "data"),
            error=plan.get("fail_error", "data verification failed"),
        )
        return hb
    if age < prepare_s:
        return hb
    hb.update(phase="running", step="launch", launcher_state="running", launcher_alive=True,
              push_seq=int((age - prepare_s) // 300), push_last_ok_epoch=t)
    if outcome == "hang" and age >= prepare_s + plan.get("hang_s", 1800):
        hb["epoch"] = started + prepare_s + plan.get("hang_s", 1800)
        return hb
    stop_at = session.get("stop_requested")
    if stop_at is not None and t - stop_at >= plan.get("stop_delay_s", 120):
        pushing = t - stop_at < plan.get("stop_delay_s", 120) + plan.get("finalize_s", 0)
        hb.update(phase="finalizing" if pushing else "finished", launcher_state="stopped",
                  launcher_alive=False, launcher_exit_code=143, final_push_ok=not pushing)
        return hb
    if outcome in ("relay_timeout", "completed", "launcher_failed") and age >= prepare_s + run_s:
        state = "failed" if outcome == "launcher_failed" else outcome
        hb.update(phase="finished", launcher_state=state, launcher_alive=False,
                  launcher_exit_code=1 if state == "failed" else 0, final_push_ok=True)
    return hb


def main():
    import fcntl

    # One fake at a time: the anchor runs in the background beside the other commands.
    lock = open(ROOT / "lock", "w")
    fcntl.flock(lock, fcntl.LOCK_EX)
    args = sys.argv[1:]
    with (ROOT / "calls.jsonl").open("a") as fh:
        fh.write(json.dumps({"t": now(), "argv": args}) + "\n")
    scenario = load("scenario.json", {})
    state = load("state.json", {"sessions": {}, "incarnations": {}, "orphans": 0})
    cmd = args[0]
    name = opt(args, "-s")
    t = now()
    session = state["sessions"].get(name) if name else None
    if session is not None:
        plan = plan_for(scenario, name, session["incarnation"])
        if lost(session, plan, t):
            del state["sessions"][name]
            save("state.json", state)
            session = None
            if cmd == "status":
                print("[colab] Pruned 1 stale local session(s).")
    if cmd == "new":
        node = scenario.get("nodes", {}).get(name, {})
        requested_hw = opt(args, "--gpu") or "CPU"
        attempts = state.setdefault("new_attempts", {})
        attempts[name] = attempts.get(name, 0) + 1
        by_gpu = state.setdefault("new_attempts_by_gpu", {})
        gpu_key = f"{name}:{requested_hw}"
        by_gpu[gpu_key] = by_gpu.get(gpu_key, 0) + 1
        save("state.json", state)
        print(f"[colab] Creating session '{name}'...")
        refuse_gpus = node.get("refuse_gpus", {})
        refused_by_gpu = by_gpu[gpu_key] <= refuse_gpus.get(requested_hw, 0)
        if attempts[name] <= node.get("new_refusals", 0) or refused_by_gpu:
            print("[colab] Allocation refused (precondition failed). This can mean too many "
                  "active sessions, or a temporary usage or capacity limit for the requested "
                  "runtime. Run `colab stop` to free up a session, wait and retry, or try a "
                  "different accelerator.", file=sys.stderr)
            return 1
        if name in state["sessions"]:
            state["orphans"] += 1
        state["incarnations"][name] = state["incarnations"].get(name, 0) + 1
        server_hw_cfg = node.get("server_hardware")
        if isinstance(server_hw_cfg, list):
            idx = state["incarnations"][name] - 1
            server_hw = server_hw_cfg[idx] if idx < len(server_hw_cfg) else requested_hw
        elif isinstance(server_hw_cfg, str):
            server_hw = server_hw_cfg
        else:
            server_hw = requested_hw
        state["sessions"][name] = {
            "incarnation": state["incarnations"][name], "created": t, "anchor_started": None,
            "stop_requested": None, "hardware": requested_hw, "server_hardware": server_hw,
            "high_mem": "--high-mem" in args,
        }
        save("state.json", state)
        print("[colab] Session READY.")
        return 0
    if cmd == "status":
        if session is None:
            print(f"[colab] Session '{name}' not found.")
            return 0
        shape = "High-RAM" if session.get("high_mem") else "Standard"
        print(f"[{name}] ep-{name}-{session['incarnation']} | Hardware: {session['hardware']} | "
              f"Shape: {shape} | Variant: GPU | Status: IDLE")
        return 0
    if cmd == "stop":
        if session is None:
            print(f"[colab] Session '{name}' not found.")
            return 0
        print(f"[colab] Stopping session '{name}'...")
        del state["sessions"][name]
        stopped = state.setdefault("stopped", [])
        stopped.append({"name": name, "t": t})
        save("state.json", state)
        print("[colab] Session terminated.")
        return 0
    if cmd in ("upload", "download", "exec", "url", "log") and name and session is None:
        print(f"[colab] Session '{name}' not found.")
        return 1
    if cmd == "upload":
        local, remote = args[-2], args[-1]
        vm = ROOT / "vm" / name / str(session["incarnation"])
        target = vm / remote.strip("/")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(Path(local).read_bytes())
        if remote == STOP_REQUEST and session.get("stop_requested") is None:
            session["stop_requested"] = t
            save("state.json", state)
        print(f"[colab] Uploaded '{local}' to '{remote}'")
        return 0
    if cmd == "download":
        remote, local = args[-2], args[-1]
        hb = heartbeat(name, session, plan, t) if remote == HEARTBEAT else None
        if hb is None:
            print(f"[colab] Download failed: File or directory not found: {remote}")
            return 1
        Path(local).write_text(json.dumps(hb))
        print(f"[colab] Downloaded '{remote}' to '{local}'")
        return 0
    if cmd == "exec":
        if session.get("anchor_started") is None:
            session["anchor_started"] = t
            save("state.json", state)
        print("V13_ANCHOR started", flush=True)
        (ROOT / f"exec_seen_{os.getpid()}").write_text(name)
        block = scenario.get("exec_blocks_s", 0)
        if block:
            (ROOT / f"exec_pid_{os.getpid()}").write_text(name)
            fcntl.flock(lock, fcntl.LOCK_UN)
            time.sleep(block)
        return 0
    if cmd == "usage":
        usage = scenario.get("usage", {"balance": 2500.0, "rate": 13.08, "assignments": 1})
        if usage.get("fail"):
            print("[colab] Warning: failed to fetch compute-unit info: boom", file=sys.stderr)
            return 1
        t0 = state.setdefault("usage_t0", t)
        save("state.json", state)
        balance = usage["balance"] - usage.get("burn_per_hour", 0.0) * (t - t0) / 3600.0
        rate_by_gpu = usage.get("rate_by_gpu")
        if isinstance(rate_by_gpu, dict):
            rate = sum(
                float(rate_by_gpu.get(s.get("server_hardware", s["hardware"]), 0.0))
                for s in state["sessions"].values()
            )
            assignments = usage.get("assignments", len(state["sessions"]))
        else:
            rate = float(usage["rate"])
            assignments = usage.get("assignments", len(state["sessions"]))
        print(f"Current balance: {balance:.2f} compute units")
        print(f"Usage rate: {rate:.2f}/hr")
        print(f"Active assignments: {assignments}")
        return 0
    if cmd == "sessions":
        if not state["sessions"]:
            print("[colab] No active sessions found on server.")
        for sname, sess in state["sessions"].items():
            hw = sess.get("server_hardware", sess["hardware"])
            print(f"[{sname}] ep-{sname}-{sess['incarnation']} | Hardware: {hw} | "
                  "Shape: Standard | Variant: GPU")
        return 0
    if cmd == "log":
        print("[2026-11-29 20:00:00] EVENT: session_created")
        return 0
    if cmd == "url":
        print(f"https://colab.research.google.com/notebooks/empty.ipynb?dbu=%2Ftun%2Fm%2Fep-{name}")
        return 0
    print(f"fake colab: unsupported command {cmd}", file=sys.stderr)
    return 2


sys.exit(main())
"""

FAKE_RCLONE = r"""
import json, os, sys
from pathlib import Path

ROOT = Path(os.environ["FAKE_COLAB_DIR"])
args = sys.argv[1:]
with (ROOT / "rclone_calls.jsonl").open("a") as fh:
    fh.write(json.dumps(args) + "\n")
if args[:2] == ["config", "show"]:
    print(f"[{args[2]}]\ntype = drive\nscope = drive.file\n"
          'token = {"access_token":"SECRET_PLACEHOLDER","refresh_token":"SECRET_PLACEHOLDER"}')
    sys.exit(0)
if args[0] == "cat":
    remote = args[1].split(":", 1)[1]
    path = ROOT / "drive" / remote
    if not path.exists():
        print("ERROR : object not found", file=sys.stderr)
        sys.exit(4)
    sys.stdout.write(path.read_text())
    sys.exit(0)
if args[0] == "version":
    print("rclone v1.76.0")
    sys.exit(0)
print("fake rclone: unsupported " + " ".join(args), file=sys.stderr)
sys.exit(2)
""".replace("SECRET_PLACEHOLDER", FAKE_SECRET)


def _write_exe(path: Path, python_source: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"#!{sys.executable}\n{python_source}")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


class FakeClock:
    """Deterministic clock shared with the fake colab through a file."""

    def __init__(self, root: Path, start: float = T0) -> None:
        self._file = root / "clock"
        self.now = start
        self.sleeps: list[float] = []
        self._flush()

    def _flush(self) -> None:
        self._file.write_text(repr(self.now))

    def time(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds
        self._flush()


class Harness:
    def __init__(self, tmp_path: Path, watcher_mod: Any) -> None:
        self.mod = watcher_mod
        self.root = tmp_path / "fake"
        self.root.mkdir()
        self.bin = tmp_path / "bin"
        self.colab = _write_exe(self.bin / "colab", FAKE_COLAB)
        self.rclone = _write_exe(self.bin / "rclone", FAKE_RCLONE)
        self.clock = FakeClock(self.root)
        self.state_dir = tmp_path / "watcher_state"
        os.environ["FAKE_COLAB_DIR"] = str(self.root)

    def scenario(self, value: dict[str, Any]) -> None:
        (self.root / "scenario.json").write_text(json.dumps(value))

    def config(self, **overrides: Any) -> Any:
        base: dict[str, Any] = {
            "nodes": ["f1"],
            "campaign_id": "v13-test",
            "drive_remote": "gdrive:mars-titan-v13",
            "state_dir": self.state_dir,
            "ccu_rate": 13.08,
            "ccu_cap": 2000.0,
            "ccu_reserve": 40.0,
            "colab_bin": str(self.colab),
            "rclone_bin": str(self.rclone),
            "bootstrap_script": BOOTSTRAP_PATH,
            "poll_seconds": 120.0,
            "fail_fast": True,
        }
        base.update(overrides)
        return self.mod.WatcherConfig(**base)

    def watcher(self, **overrides: Any) -> Any:
        watcher = self.mod.Watcher(
            self.config(**overrides), clock=self.clock.time, sleep=self.clock.sleep
        )
        if watcher.cfg.dry_run:
            return watcher
        start = watcher.backend.start_anchor

        def start_and_wait(session: str, anchor_file: Path, log_path: Path) -> Any:
            # The anchor is a background process; wait until the fake has registered it so the
            # fake clock cannot advance in between (the real clock has no such race).
            proc = start(session, anchor_file, log_path)
            deadline = time.monotonic() + 120.0
            while proc is not None and time.monotonic() < deadline:
                if (self.root / f"exec_seen_{proc.pid}").exists() or proc.poll() is not None:
                    break
                time.sleep(0.02)
            return proc

        watcher.backend.start_anchor = start_and_wait
        return watcher

    def calls(self, command: str | None = None) -> list[list[str]]:
        path = self.root / "calls.jsonl"
        if not path.exists():
            return []
        rows = [json.loads(line)["argv"] for line in path.read_text().splitlines()]
        return [r for r in rows if command is None or r[0] == command]

    def fake_state(self) -> dict[str, Any]:
        path = self.root / "state.json"
        return json.loads(path.read_text()) if path.exists() else {"sessions": {}, "orphans": 0}

    def uploaded(self, node: str, incarnation: int, remote: str) -> Path:
        return self.root / "vm" / node / str(incarnation) / remote.strip("/")


@pytest.fixture
def harness(tmp_path: Path, watcher_mod: Any, monkeypatch: pytest.MonkeyPatch) -> Harness:
    monkeypatch.setenv("FAKE_COLAB_DIR", str(tmp_path / "fake"))
    return Harness(tmp_path, watcher_mod)


# ---------------------------------------------------------------------------
# 1. Pure helpers: CLI output parsing and the CCU ledger
# ---------------------------------------------------------------------------


def test_parse_status_output_matches_real_cli_formats(watcher_mod: Any) -> None:
    idle = "[f1] ep-123 | Hardware: G4 | Shape: Standard | Variant: GPU | Status: IDLE"
    status = watcher_mod.parse_status_output(idle, "f1")
    assert status.exists and status.hardware == "G4" and status.busy is False

    busy = "[f1] ep-123 | Hardware: G4 | Shape: High-RAM | Variant: GPU | Status: BUSY (exec(a.py))"
    status = watcher_mod.parse_status_output(busy, "f1")
    assert status.exists and status.busy is True

    gone = "[colab] Pruned 1 stale local session(s).\n[colab] Session 'f1' not found."
    assert watcher_mod.parse_status_output(gone, "f1").exists is False
    assert watcher_mod.parse_status_output(idle, "f2").exists is False
    assert watcher_mod.parse_status_output("", "f1").exists is False


def test_parse_usage_output_matches_real_cli_format(watcher_mod: Any) -> None:
    text = "Current balance: 1987.50 compute units\nUsage rate: 13.08/hr\nActive assignments: 1\n"
    usage = watcher_mod.parse_usage_output(text)
    assert usage is not None
    assert usage.balance == pytest.approx(1987.5)
    assert usage.rate_hourly == pytest.approx(13.08)
    assert usage.assignments == 1
    assert watcher_mod.parse_usage_output("[colab] Warning: failed") is None


def test_ccu_ledger_is_hours_times_rate_with_cap_and_reserve(watcher_mod: Any) -> None:
    ledger = watcher_mod.CcuLedger(
        rate=10.0, cap=100.0, reserve=10.0, budgets={"a": 45.0, "b": 45.0}
    )
    assert ledger.usable == pytest.approx(90.0)
    ledger.open("a", 0.0)
    assert ledger.spent_node("a", 3600.0) == pytest.approx(10.0)
    ledger.close("a", 7200.0, "relay_timeout")
    assert ledger.spent_node("a", 99_999.0) == pytest.approx(20.0)  # closed sessions stop counting
    ledger.open("a", 7200.0)
    ledger.open("b", 7200.0)
    now = 7200.0 + 1800.0
    assert ledger.spent_total(now) == pytest.approx(20.0 + 5.0 + 5.0)
    assert ledger.active_count() == 2
    assert not ledger.hard_exceeded(now)
    # Node "a" hits its own budget at 45 CCU: 20 spent + 2.5 h more.
    assert not ledger.node_exhausted("a", 7200.0 + 2.4 * 3600.0)
    assert ledger.node_exhausted("a", 7200.0 + 2.5 * 3600.0)
    # The soft threshold fires one grace period earlier than the hard one.
    assert ledger.node_needs_graceful_stop("a", 7200.0 + 2.3 * 3600.0, grace_hours=0.25)
    assert not ledger.node_needs_graceful_stop("a", 7200.0 + 2.0 * 3600.0, grace_hours=0.25)
    # Global hard cap: usable (cap - reserve) may never be exceeded.
    assert ledger.hard_exceeded(7200.0 + 3.5 * 3600.0)
    assert ledger.hours_affordable("b", 7200.0) == pytest.approx(4.5)


def test_config_validation_rejects_unsafe_budgets(harness: Harness, watcher_mod: Any) -> None:
    with pytest.raises(ValueError, match="ccu_rate"):
        harness.config(ccu_rate=0.0).validate()
    with pytest.raises(ValueError, match="reserve"):
        harness.config(ccu_cap=100.0, ccu_reserve=100.0).validate()
    with pytest.raises(ValueError, match="reserve"):
        # Five nodes polling every 20 minutes can overshoot more than a 1 CCU reserve.
        harness.config(nodes=list(FAMILIES), ccu_reserve=1.0, poll_seconds=1200.0).validate()
    with pytest.raises(ValueError, match="node"):
        harness.config(nodes=["f9"]).validate()
    with pytest.raises(ValueError, match="relay"):
        harness.config(relay_hours=23.9, hard_relay_hours=23.0).validate()
    harness.config(nodes=list(FAMILIES)).validate()


# ---------------------------------------------------------------------------
# 2. Watcher scenarios against the fake colab executable
# ---------------------------------------------------------------------------


def _reasons(watcher: Any, node: str) -> list[str]:
    return [s["close_reason"] for s in watcher.state["nodes"][node]["sessions"]]


def test_relay_stops_the_old_session_recreates_it_and_resumes(harness: Harness) -> None:
    harness.scenario(
        {
            "nodes": {
                "f1": {
                    "incarnations": [
                        {"prepare_s": 600, "outcome": "relay_timeout", "run_s": 7200},
                        {"prepare_s": 600, "outcome": "completed", "run_s": 3600},
                    ]
                }
            }
        }
    )
    watcher = harness.watcher(poll_seconds=300.0)
    assert watcher.run() == 0
    node = watcher.state["nodes"]["f1"]
    assert node["phase"] == "completed"
    assert _reasons(watcher, "f1") == ["relay_timeout", "completed"]

    sequence = [c[0] for c in harness.calls() if c[0] in ("new", "stop")]
    assert sequence == ["new", "stop", "new", "stop"]
    assert harness.calls("new")[0] == ["new", "-s", "f1", "--gpu", "G4"]
    assert harness.fake_state()["sessions"] == {}
    assert harness.fake_state()["orphans"] == 0

    for incarnation in (1, 2):
        env = harness.uploaded("f1", incarnation, "/content/v13_node.env").read_text()
        assert "V13_NODE=f1\n" in env
        assert "V13_CAMPAIGN_ID=v13-test\n" in env
        assert f"V13_RELAY_INDEX={incarnation}\n" in env
        assert "V13_DRIVE_REMOTE=gdrive:mars-titan-v13\n" in env
        assert "V13_RELAY_HOURS=22.5\n" in env
        assert "V13_CCU_RATE=13.08\n" in env
        assert "V13_HARDWARE=rtx_pro_6000\n" in env
        script = harness.uploaded("f1", incarnation, "/content/colab_g4_bootstrap_v13.sh")
        assert script.read_bytes() == BOOTSTRAP_PATH.read_bytes()
        assert harness.uploaded("f1", incarnation, "/content/v13_rclone.conf").exists()
    execs = harness.calls("exec")
    assert execs and all(c[1:5] == ["-s", "f1", "--timeout", "0"] for c in execs)

    persisted = json.loads((harness.state_dir / "watcher_state.json").read_text())
    assert persisted["nodes"]["f1"]["phase"] == "completed"
    # CCU = elapsed hours x configured rate, summed over both sessions.
    hours = sum((s["closed_epoch"] - s["created_epoch"]) / 3600.0 for s in node["sessions"])
    assert watcher.ledger.spent_total(harness.clock.now) == pytest.approx(hours * 13.08)
    assert 3.3 < hours < 3.9


def test_session_crash_is_detected_recreated_and_billed_until_detection(harness: Harness) -> None:
    harness.scenario(
        {
            "nodes": {
                "f1": {
                    "incarnations": [
                        {"prepare_s": 600, "outcome": "crash", "crash_s": 2400},
                        {"prepare_s": 600, "outcome": "completed", "run_s": 1800},
                    ]
                }
            }
        }
    )
    watcher = harness.watcher(poll_seconds=300.0)
    assert watcher.run() == 0
    assert _reasons(watcher, "f1") == ["lost", "completed"]
    assert len(harness.calls("new")) == 2
    # The vanished session cannot be stopped; only the second one is.
    assert len(harness.fake_state()["stopped"]) == 1
    first = watcher.state["nodes"]["f1"]["sessions"][0]
    assert first["closed_epoch"] - first["created_epoch"] >= 2400
    assert harness.fake_state()["orphans"] == 0
    env = harness.uploaded("f1", 2, "/content/v13_node.env").read_text()
    assert "V13_RELAY_INDEX=2\n" in env


def test_lost_session_with_final_marker_on_drive_is_not_recreated(harness: Harness) -> None:
    # The VM unassigned itself after a verified final push: Drive says the node completed.
    harness.scenario(
        {
            "nodes": {
                "f1": {"incarnations": [{"prepare_s": 600, "outcome": "crash", "crash_s": 1800}]}
            }
        }
    )
    marker = (
        harness.root / "drive" / "mars-titan-v13" / "runs" / "v13-test" / "f1" / "_SYNC_OK.json"
    )
    marker.parent.mkdir(parents=True)
    marker.write_text(
        json.dumps({"final": True, "launcher_state": "completed", "relay_index": 1, "seq": 9})
    )
    watcher = harness.watcher(poll_seconds=300.0)
    assert watcher.run() == 0
    assert watcher.state["nodes"]["f1"]["phase"] == "completed"
    assert len(harness.calls("new")) == 1


def test_ccu_cap_stops_every_node_and_is_never_exceeded(harness: Harness) -> None:
    harness.scenario({"default": {"prepare_s": 600, "outcome": "overrun", "stop_delay_s": 300}})
    watcher = harness.watcher(
        nodes=["f1", "f2"], ccu_rate=100.0, ccu_cap=400.0, ccu_reserve=50.0, poll_seconds=120.0
    )
    assert watcher.run() == harness.mod.EXIT_CODES["budget_exhausted"]
    for node in ("f1", "f2"):
        assert watcher.state["nodes"][node]["phase"] == "budget_exhausted"
    spent = watcher.ledger.spent_total(harness.clock.now)
    assert spent <= 350.0 + 1e-9  # never above cap - reserve
    assert spent < 400.0
    assert spent > 280.0  # and the budget was actually used
    assert harness.fake_state()["sessions"] == {}
    # Graceful path first: a stop request reaches each VM before its session is stopped.
    for node in ("f1", "f2"):
        assert harness.uploaded(node, 1, "/content/v13_stop_request").exists()
        assert _reasons(watcher, node) == ["budget"]
    assert len(harness.calls("new")) == 2  # nothing is recreated once the budget is gone


def test_node_budget_is_enforced_per_node(harness: Harness) -> None:
    harness.scenario({"default": {"prepare_s": 300, "outcome": "overrun", "stop_delay_s": 120}})
    watcher = harness.watcher(
        nodes=["f1", "f2"],
        ccu_rate=100.0,
        ccu_cap=1000.0,
        ccu_reserve=50.0,
        node_budgets={"f1": 100.0, "f2": 300.0},
        poll_seconds=60.0,
    )
    watcher.run()
    now = harness.clock.now
    assert watcher.ledger.spent_node("f1", now) <= 100.0 + 1e-9
    assert 200.0 < watcher.ledger.spent_node("f2", now) <= 300.0 + 1e-9
    assert watcher.state["nodes"]["f1"]["phase"] == "budget_exhausted"


def test_completed_node_is_stopped_exactly_once(harness: Harness) -> None:
    harness.scenario({"default": {"prepare_s": 600, "outcome": "completed", "run_s": 1800}})
    watcher = harness.watcher(poll_seconds=300.0)
    assert watcher.run() == 0
    assert harness.calls("stop") == [["stop", "-s", "f1"]]
    assert harness.fake_state()["sessions"] == {}
    assert _reasons(watcher, "f1") == ["completed"]


def test_hard_relay_limit_requests_stop_then_relays(harness: Harness) -> None:
    harness.scenario(
        {
            "nodes": {
                "f1": {
                    "incarnations": [
                        {"prepare_s": 600, "outcome": "overrun", "stop_delay_s": 240},
                        {"prepare_s": 600, "outcome": "completed", "run_s": 1800},
                    ]
                }
            }
        }
    )
    watcher = harness.watcher(
        relay_hours=2.0, hard_relay_hours=2.5, max_session_hours=3.0, poll_seconds=120.0
    )
    assert watcher.run() == 0
    assert _reasons(watcher, "f1") == ["hard_relay", "completed"]
    first = watcher.state["nodes"]["f1"]["sessions"][0]
    age_hours = (first["closed_epoch"] - first["created_epoch"]) / 3600.0
    assert 2.5 <= age_hours < 3.0
    assert harness.uploaded("f1", 1, "/content/v13_stop_request").exists()


def _overrun_then_complete() -> dict[str, Any]:
    return {
        "nodes": {
            "f1": {
                "incarnations": [
                    {"prepare_s": 600, "outcome": "overrun", "stop_delay_s": 10**9},
                    {"prepare_s": 600, "outcome": "completed", "run_s": 1800},
                ]
            }
        }
    }


def test_unresponsive_session_is_force_stopped_after_the_stop_grace(harness: Harness) -> None:
    harness.scenario(_overrun_then_complete())
    watcher = harness.watcher(
        relay_hours=2.0,
        hard_relay_hours=2.5,
        max_session_hours=3.0,
        poll_seconds=120.0,
        stop_grace_seconds=900.0,
    )
    assert watcher.run() == 0
    assert _reasons(watcher, "f1") == ["hard_relay", "completed"]
    first = watcher.state["nodes"]["f1"]["sessions"][0]
    assert first["forced"] is True
    age_hours = (first["closed_epoch"] - first["created_epoch"]) / 3600.0
    assert 2.75 <= age_hours <= 2.75 + 120.0 / 3600.0


def test_no_session_outlives_max_session_hours(harness: Harness) -> None:
    harness.scenario(_overrun_then_complete())
    watcher = harness.watcher(
        relay_hours=2.0,
        hard_relay_hours=2.5,
        max_session_hours=3.0,
        poll_seconds=120.0,
        stop_grace_seconds=7200.0,
    )
    assert watcher.run() == 0
    first = watcher.state["nodes"]["f1"]["sessions"][0]
    assert first["forced"] is True and first["close_reason"] == "hard_relay"
    assert (first["closed_epoch"] - first["created_epoch"]) / 3600.0 <= 3.0 + 1e-9


def test_a_long_final_push_is_not_cut_short_by_the_stop_grace(harness: Harness) -> None:
    # After the stop request the VM spends 40 minutes pushing checkpoints: the watcher waits.
    harness.scenario(
        {
            "nodes": {
                "f1": {
                    "incarnations": [
                        {
                            "prepare_s": 600,
                            "outcome": "overrun",
                            "stop_delay_s": 120,
                            "finalize_s": 2400,
                        },
                        {"prepare_s": 600, "outcome": "completed", "run_s": 1800},
                    ]
                }
            }
        }  # fmt: skip
    )
    watcher = harness.watcher(
        relay_hours=2.0,
        hard_relay_hours=2.5,
        max_session_hours=4.0,
        poll_seconds=120.0,
        stop_grace_seconds=600.0,
    )
    assert watcher.run() == 0
    first = watcher.state["nodes"]["f1"]["sessions"][0]
    assert first["close_reason"] == "hard_relay" and first["forced"] is False
    age = first["closed_epoch"] - first["created_epoch"]
    assert 2.5 * 3600 + 2520 <= age <= 2.5 * 3600 + 2520 + 240


def test_a_bootstrap_that_never_finishes_preparing_is_abandoned(harness: Harness) -> None:
    harness.scenario({"default": {"prepare_s": 10**9, "outcome": "completed"}})
    watcher = harness.watcher(poll_seconds=120.0, max_prepare_seconds=1800.0, max_failures=1)
    assert watcher.run() == harness.mod.EXIT_CODES["failed"]
    node = watcher.state["nodes"]["f1"]
    assert (
        _reasons(watcher, "f1") == ["bootstrap_failed"] and "still preparing" in node["last_error"]
    )
    session = node["sessions"][0]
    assert 1800 < session["closed_epoch"] - session["created_epoch"] <= 1800 + 240


def test_stale_heartbeat_recreates_the_session(harness: Harness) -> None:
    harness.scenario(
        {
            "nodes": {
                "f1": {
                    "incarnations": [
                        {"prepare_s": 600, "outcome": "hang", "hang_s": 1200},
                        {"prepare_s": 600, "outcome": "completed", "run_s": 1800},
                    ]
                }
            }
        }
    )
    watcher = harness.watcher(poll_seconds=120.0, stale_seconds=900.0)
    assert watcher.run() == 0
    assert _reasons(watcher, "f1") == ["stale_heartbeat", "completed"]
    assert watcher.state["nodes"]["f1"]["failures"] == 1


def test_bootstrap_failure_is_retried_then_the_node_fails(harness: Harness) -> None:
    harness.scenario({"default": {"prepare_s": 300, "outcome": "bootstrap_failed"}})
    watcher = harness.watcher(poll_seconds=120.0, max_failures=2)
    assert watcher.run() == harness.mod.EXIT_CODES["failed"]
    node = watcher.state["nodes"]["f1"]
    assert node["phase"] == "failed"
    assert "data verification failed" in node["last_error"]
    assert len(harness.calls("new")) == 2
    assert harness.fake_state()["sessions"] == {}


def test_launcher_failure_counts_as_failure(harness: Harness) -> None:
    harness.scenario({"default": {"prepare_s": 300, "outcome": "launcher_failed", "run_s": 600}})
    watcher = harness.watcher(poll_seconds=120.0, max_failures=1)
    assert watcher.run() == harness.mod.EXIT_CODES["failed"]
    assert _reasons(watcher, "f1") == ["launcher_failed"]
    assert len(harness.calls("new")) == 1


def test_allocation_refusal_backs_off_and_costs_nothing(harness: Harness) -> None:
    harness.scenario(
        {
            "nodes": {"f1": {"new_refusals": 2}},
            "default": {"prepare_s": 300, "outcome": "completed", "run_s": 600},
        }
    )
    watcher = harness.watcher(poll_seconds=120.0)
    assert watcher.run() == 0
    assert len(harness.calls("new")) == 3
    sessions = watcher.state["nodes"]["f1"]["sessions"]
    assert len(sessions) == 1  # refused attempts never open a billed session
    # Exponential backoff: the third attempt is at least 2 + 4 minutes after the first.
    assert sessions[0]["created_epoch"] - T0 >= 360.0


def test_refused_allocations_are_retried_at_a_steady_slow_pace(harness: Harness) -> None:
    harness.scenario(
        {
            "nodes": {"f1": {"new_refusals": 4}},
            "default": {"prepare_s": 300, "outcome": "completed", "run_s": 600},
        }
    )
    watcher = harness.watcher(poll_seconds=120.0)
    assert watcher.run() == 0
    assert len(harness.calls("new")) == 5
    lines = (harness.state_dir / "events.jsonl").read_text().splitlines()
    refused = [e for e in map(json.loads, lines) if e.get("event") == "session_refused"]
    # No bursts and no exponential ramp-up: accounts were flagged for rapid retry loops.
    assert [e["retry_in_s"] for e in refused] == [900, 900, 900, 900]
    gaps = [b["epoch"] - a["epoch"] for a, b in zip(refused, refused[1:], strict=False)]
    assert all(gap >= 900.0 for gap in gaps)
    assert len(watcher.state["nodes"]["f1"]["sessions"]) == 1


def test_server_hardware_downgrade_is_stopped_immediately_without_credentials_or_failure_budget(
    harness: Harness,
) -> None:
    # Pre-existing downgraded T4 (adopted path) + two server-side downgrades (L4, CPU) where
    # 'colab status' still reports the requested G4 while 'colab sessions' exposes the downgrade.
    subprocess.run([str(harness.colab), "new", "-s", "f1", "--gpu", "T4"], check=True)
    harness.scenario(
        {
            "nodes": {
                "f1": {
                    # Incarnation 1 was the pre-existing T4 above; 2=L4, 3=CPU, 4=G4.
                    "server_hardware": ["T4", "L4", "CPU", "G4"],
                    "incarnations": [
                        {"prepare_s": 300, "outcome": "completed", "run_s": 600},
                        {"prepare_s": 300, "outcome": "completed", "run_s": 600},
                        {"prepare_s": 300, "outcome": "completed", "run_s": 600},
                        {"prepare_s": 300, "outcome": "completed", "run_s": 600},
                    ],
                }
            }
        }
    )
    watcher = harness.watcher(poll_seconds=120.0, new_retry_seconds=300.0, max_failures=1)
    assert watcher.run() == 0
    node = watcher.state["nodes"]["f1"]
    assert node["phase"] == "completed"
    assert node["failures"] == 0  # hardware downgrades never burn node failure budget
    assert len(node["sessions"]) == 1  # only the genuine G4 entered the ledger
    # Zero credentials or bootstrap files ever reached incarnations 1, 2, or 3.
    for bad_inc in (1, 2, 3):
        assert not harness.uploaded("f1", bad_inc, "/content/v13_rclone.conf").exists()
        assert not harness.uploaded("f1", bad_inc, "/content/colab_g4_bootstrap_v13.sh").exists()
    assert harness.uploaded("f1", 4, "/content/v13_rclone.conf").exists()
    # All 3 downgraded sessions + the completed G4 were cleanly stopped.
    assert len(harness.calls("stop")) == 4
    events = [
        json.loads(line) for line in (harness.state_dir / "events.jsonl").read_text().splitlines()
    ]
    wrong = [e for e in events if e.get("event") == "wrong_hardware"]
    assert [e["got"] for e in wrong] == ["T4", "L4", "CPU"]


def test_gpu_check_failure_does_not_burn_node_failures(harness: Harness) -> None:
    harness.scenario(
        {
            "nodes": {
                "f1": {
                    "incarnations": [
                        {
                            "prepare_s": 120,
                            "outcome": "bootstrap_failed",
                            "fail_step": "gpu_check",
                            "fail_error": "GPU check failed: Tesla T4",
                        },
                        {
                            "prepare_s": 120,
                            "outcome": "bootstrap_failed",
                            "fail_step": "gpu_check",
                            "fail_error": "GPU check failed: NVIDIA L4",
                        },
                        {"prepare_s": 120, "outcome": "completed", "run_s": 600},
                    ]
                }
            }
        }
    )
    watcher = harness.watcher(poll_seconds=120.0, new_retry_seconds=300.0, max_failures=1)
    assert watcher.run() == 0
    node = watcher.state["nodes"]["f1"]
    assert node["phase"] == "completed"
    assert node["failures"] == 0
    assert _reasons(watcher, "f1") == ["wrong_hardware", "wrong_hardware", "completed"]
    new_calls = [
        json.loads(line)
        for line in (harness.root / "calls.jsonl").read_text().splitlines()
        if json.loads(line)["argv"][0] == "new"
    ]
    assert len(new_calls) == 3
    gaps = [b["t"] - a["t"] for a, b in zip(new_calls, new_calls[1:], strict=False)]
    assert all(gap >= 300.0 for gap in gaps)


def test_global_new_stagger_rotates_pending_nodes_without_bursts(harness: Harness) -> None:
    harness.scenario(
        {
            "nodes": {
                "f1": {"new_refusals": 2},
                "f5": {"new_refusals": 2},
            },
            "default": {"prepare_s": 300, "outcome": "completed", "run_s": 600},
        }
    )
    watcher = harness.watcher(nodes=["f1", "f5"], poll_seconds=120.0, new_retry_seconds=300.0)
    assert watcher.run() == 0
    new_calls = [
        json.loads(line)
        for line in (harness.root / "calls.jsonl").read_text().splitlines()
        if json.loads(line)["argv"][0] == "new"
    ]
    names = [c["argv"][2] for c in new_calls]
    assert names == ["f1", "f5", "f1", "f5", "f1", "f5"]
    gaps = [b["t"] - a["t"] for a, b in zip(new_calls, new_calls[1:], strict=False)]
    assert all(gap >= 300.0 for gap in gaps), gaps


def test_node_env_and_session_prefix_reach_the_right_vm(harness: Harness) -> None:
    harness.scenario({"default": {"prepare_s": 300, "outcome": "completed", "run_s": 600}})
    watcher = harness.watcher(
        nodes=["f1", "f3"],
        poll_seconds=120.0,
        session_prefix="lad-",
        extra_env={"V13_REQUIRE_MPS": "1", "V13_LAUNCHER_EXTRA_ARGS": "--blocks quant40"},
        node_env={"f1": {"V13_LAUNCHER_EXTRA_ARGS": "--blocks quant40 --extra-nodes f2"}},
    )
    assert watcher.run() == 0
    assert sorted(c[2] for c in harness.calls("new")) == ["lad-f1", "lad-f3"]
    host = harness.uploaded("lad-f1", 1, "/content/v13_node.env").read_text()
    plain = harness.uploaded("lad-f3", 1, "/content/v13_node.env").read_text()
    assert "V13_NODE=f1\n" in host and "V13_NODE=f3\n" in plain
    assert "V13_LAUNCHER_EXTRA_ARGS=--blocks quant40 --extra-nodes f2\n" in host
    assert "V13_LAUNCHER_EXTRA_ARGS=--blocks quant40\n" in plain
    assert "V13_REQUIRE_MPS=1\n" in host and "V13_REQUIRE_MPS=1\n" in plain
    for bad in (
        {"node_env": {"f5": {"V13_X": "1"}}},
        {"node_env": {"f1": {"PATH": "/tmp"}}},
        {"node_env": {"f1": {"V13_X": "a;b"}}},
        {"session_prefix": "bad prefix"},
        {"new_retry_seconds": 60.0},
    ):
        with pytest.raises(ValueError):
            harness.config(nodes=["f1", "f3"], **bad).validate()


def test_existing_session_is_adopted_instead_of_duplicated(harness: Harness) -> None:
    harness.scenario({"default": {"prepare_s": 300, "outcome": "completed", "run_s": 600}})
    subprocess.run([str(harness.colab), "new", "-s", "f1", "--gpu", "G4"], check=True)
    watcher = harness.watcher(poll_seconds=120.0)
    assert watcher.run() == 0
    assert len(harness.calls("new")) == 1  # only the manual one above
    assert harness.fake_state()["orphans"] == 0
    assert watcher.state["nodes"]["f1"]["phase"] == "completed"


def test_state_survives_a_watcher_restart(harness: Harness) -> None:
    harness.scenario({"default": {"prepare_s": 600, "outcome": "completed", "run_s": 3600}})
    first = harness.watcher(poll_seconds=300.0)
    for _ in range(4):
        first.step()
        harness.clock.sleep(300.0)
    assert first.state["nodes"]["f1"]["phase"] == "running"
    created = first.state["nodes"]["f1"]["sessions"][0]["created_epoch"]
    first.close()

    second = harness.watcher(poll_seconds=300.0)
    assert second.state["nodes"]["f1"]["sessions"][0]["created_epoch"] == created
    assert second.run() == 0
    assert len(harness.calls("new")) == 1
    assert _reasons(second, "f1") == ["completed"]
    assert second.ledger.spent_node("f1", harness.clock.now) == pytest.approx(
        (second.state["nodes"]["f1"]["sessions"][0]["closed_epoch"] - created) / 3600.0 * 13.08
    )


def test_operator_stop_request_ends_the_node_gracefully(harness: Harness, watcher_mod: Any) -> None:
    harness.scenario({"default": {"prepare_s": 300, "outcome": "overrun", "stop_delay_s": 120}})
    watcher = harness.watcher(poll_seconds=120.0)
    for _ in range(5):
        watcher.step()
        harness.clock.sleep(120.0)
    assert watcher.state["nodes"]["f1"]["phase"] == "running"
    watcher_mod.request_stop(harness.state_dir, ["f1"])
    assert watcher.run() == harness.mod.EXIT_CODES["stopped"]
    assert watcher.state["nodes"]["f1"]["phase"] == "stopped"
    assert _reasons(watcher, "f1") == ["operator"]
    assert harness.fake_state()["sessions"] == {}
    assert len(harness.calls("new")) == 1


def test_dry_run_never_invokes_colab_or_rclone(
    harness: Harness, capsys: pytest.CaptureFixture[str]
) -> None:
    watcher = harness.watcher(nodes=list(FAMILIES), dry_run=True, poll_seconds=300.0)
    code = watcher.run()
    out = capsys.readouterr().out
    assert not (harness.root / "calls.jsonl").exists()
    assert not (harness.root / "rclone_calls.jsonl").exists()
    assert "DRY-RUN" in out
    assert "new -s f1 --gpu G4" in out
    assert "stop -s f5" in out
    # 5 nodes x 48 h x 13.08 CCU/h does not fit in 2000 CCU: the dry run must say so.
    assert code == harness.mod.EXIT_CODES["budget_exhausted"]
    spent = watcher.ledger.spent_total(watcher.now())
    assert spent <= 1960.0 + 1e-6
    hours = [watcher.ledger.spent_node(n, watcher.now()) / 13.08 for n in FAMILIES]
    assert all(29.0 < h < 30.1 for h in hours)


def test_dry_run_completes_when_the_budget_allows(harness: Harness) -> None:
    watcher = harness.watcher(
        nodes=["f1", "f2"], dry_run=True, poll_seconds=300.0, dry_run_complete_hours=48.0
    )
    assert watcher.run() == 0
    for node in ("f1", "f2"):
        reasons = _reasons(watcher, node)
        assert reasons[-1] == "completed"
        assert reasons.count("relay_timeout") == 2  # 48 h of training needs three sessions


def test_rclone_credential_reaches_the_vm_but_is_never_printed_or_kept(
    harness: Harness, capsys: pytest.CaptureFixture[str]
) -> None:
    harness.scenario({"default": {"prepare_s": 300, "outcome": "completed", "run_s": 600}})
    watcher = harness.watcher(poll_seconds=120.0)
    assert watcher.run() == 0
    captured = capsys.readouterr()
    conf = harness.uploaded("f1", 1, "/content/v13_rclone.conf").read_text()
    assert FAKE_SECRET in conf and conf.startswith("[gdrive]")
    assert FAKE_SECRET not in captured.out + captured.err
    assert FAKE_SECRET not in (harness.root / "calls.jsonl").read_text()
    leaked = [
        str(p)
        for p in harness.state_dir.rglob("*")
        if p.is_file() and FAKE_SECRET in p.read_text(errors="replace")
    ]
    assert leaked == []


def test_anchor_processes_are_reaped(harness: Harness) -> None:
    harness.scenario(
        {"exec_blocks_s": 300, "default": {"prepare_s": 300, "outcome": "completed", "run_s": 600}}
    )
    watcher = harness.watcher(poll_seconds=120.0)
    assert watcher.run() == 0
    watcher.close()
    pids = [int(p.name.rsplit("_", 1)[1]) for p in harness.root.glob("exec_pid_*")]
    assert pids
    deadline = time.monotonic() + 10.0
    alive = pids
    while alive and time.monotonic() < deadline:
        alive = [pid for pid in alive if _pid_alive(pid)]
        time.sleep(0.05)
    assert alive == []


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    try:
        with open(f"/proc/{pid}/stat") as fh:
            return fh.read().rsplit(")", 1)[1].split()[0] != "Z"
    except OSError:
        return False


def test_usage_probe_is_recorded_and_rate_mismatch_is_flagged(harness: Harness) -> None:
    harness.scenario(
        {
            "usage": {"balance": 1500.0, "rate": 26.16, "assignments": 1},
            "default": {"prepare_s": 300, "outcome": "completed", "run_s": 600},
        }
    )
    watcher = harness.watcher(poll_seconds=120.0)
    assert watcher.run() == 0
    usage = watcher.state["usage"]
    assert usage["balance"] == pytest.approx(1500.0)
    events = [json.loads(x) for x in (harness.state_dir / "events.jsonl").read_text().splitlines()]
    assert any(e["event"] == "ccu_rate_mismatch" for e in events)


def test_real_balance_drop_stops_everything_even_if_the_rate_was_configured_too_low(
    harness: Harness,
) -> None:
    # Configured 1 CCU/h, but the account really burns 60 CCU/h: the real meter must win.
    harness.scenario(
        {
            "usage": {"balance": 500.0, "rate": 60.0, "assignments": 1, "burn_per_hour": 60.0},
            "default": {"prepare_s": 300, "outcome": "overrun", "stop_delay_s": 120},
        }
    )
    watcher = harness.watcher(
        ccu_rate=1.0, ccu_cap=100.0, ccu_reserve=10.0, poll_seconds=120.0, usage_probe_seconds=300.0
    )
    assert watcher.run() == harness.mod.EXIT_CODES["budget_exhausted"]
    session = watcher.state["nodes"]["f1"]["sessions"][0]
    hours = (session["closed_epoch"] - session["created_epoch"]) / 3600.0
    assert 1.5 <= hours <= 1.5 + 420.0 / 3600.0  # 90 usable CCU at 60 CCU/h, plus one probe
    assert harness.fake_state()["sessions"] == {}
    assert watcher.state["usage"]["real_spent_since_baseline"] >= 90.0


def test_usage_probe_failure_is_not_fatal(harness: Harness) -> None:
    harness.scenario(
        {
            "usage": {"fail": True},
            "default": {"prepare_s": 300, "outcome": "completed", "run_s": 600},
        }
    )
    assert harness.watcher(poll_seconds=120.0).run() == 0


def test_cli_status_and_stop_subcommands(
    harness: Harness, watcher_mod: Any, capsys: pytest.CaptureFixture[str]
) -> None:
    harness.scenario({"default": {"prepare_s": 300, "outcome": "completed", "run_s": 600}})
    assert harness.watcher(poll_seconds=120.0).run() == 0
    capsys.readouterr()
    assert watcher_mod.main(["status", "--state-dir", str(harness.state_dir)]) == 0
    out = capsys.readouterr().out
    assert "f1" in out and "completed" in out and "CCU" in out
    assert watcher_mod.main(["stop", "--state-dir", str(harness.state_dir), "--nodes", "f1"]) == 0
    assert (harness.state_dir / "control" / "stop_f1").exists()


# ---------------------------------------------------------------------------
# 3. Code archive and data manifest helpers
# ---------------------------------------------------------------------------


def _git(cwd: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True)


def _make_repo(root: Path) -> Path:
    repo = root / "repo"
    (repo / "scripts").mkdir(parents=True)
    (repo / "src" / "pkg").mkdir(parents=True)
    (repo / "build").mkdir()
    (repo / ".gitignore").write_text("/build/\n*.log\n")
    (repo / "pyproject.toml").write_text("[project]\nname='x'\n")
    (repo / "uv.lock").write_text("version = 1\n")
    (repo / "src" / "pkg" / "__init__.py").write_text("X = 1\n")
    (repo / "scripts" / "tracked.py").write_text("print('tracked')\n")
    _git(repo, "init", "-q")
    _git(repo, "add", ".")
    _git(repo, "-c", "user.name=t", "-c", "user.email=t@example.invalid", "commit", "-qm", "init")
    (repo / "scripts" / "untracked_new.py").write_text("print('new')\n")
    (repo / "scripts" / "tracked.py").write_text("print('modified in worktree')\n")
    (repo / "build" / "junk.bin").write_text("junk")
    (repo / "run.log").write_text("ignored")
    (repo / "scripts" / "peek_holdout_2024.py").write_text("SECRET_HOLDOUT = 1\n")
    return repo


def test_pack_code_ships_the_worktree_without_git_ignored_or_holdout_files(
    tmp_path: Path, watcher_mod: Any
) -> None:
    repo = _make_repo(tmp_path)
    result = watcher_mod.pack_code(repo, tmp_path / "out", "camp-1")
    archive = Path(result["archive"])
    assert archive.name == "repo.tar.gz" and archive.parent.name == "camp-1"
    with tarfile.open(archive) as tar:
        names = sorted(tar.getnames())
        modified = tar.extractfile("repo/scripts/tracked.py")
        assert modified is not None and b"modified in worktree" in modified.read()
    assert "repo/scripts/untracked_new.py" in names
    assert "repo/pyproject.toml" in names and "repo/uv.lock" in names
    assert not any(".git/" in n or n.endswith("/.git") for n in names)
    assert not any("junk.bin" in n or n.endswith("run.log") for n in names)
    assert not any("holdout_2024" in n for n in names)
    assert result["excluded_holdout"] == 1
    sha_line = (archive.parent / "repo.tar.gz.sha256").read_text().split()
    assert sha_line[0] == result["sha256"] and sha_line[1] == "repo.tar.gz"
    digest = subprocess.run(
        ["sha256sum", str(archive)], check=True, capture_output=True, text=True
    ).stdout.split()[0]
    assert digest == result["sha256"]
    # Deterministic: packing the same tree twice gives the same bytes.
    again = watcher_mod.pack_code(repo, tmp_path / "out2", "camp-1")
    assert again["sha256"] == result["sha256"]


def test_data_manifest_hashes_every_file_and_refuses_holdout_names(
    tmp_path: Path, watcher_mod: Any
) -> None:
    data = tmp_path / "dataset"
    (data / "blocks").mkdir(parents=True)
    (data / "blocks" / "a.npz").write_bytes(b"aaa")
    (data / "store.bin").write_bytes(b"bbbb")
    out = tmp_path / "MANIFEST.sha256"
    info = watcher_mod.build_data_manifest(data, out)
    lines = out.read_text().splitlines()
    assert [line.split("  ", 1)[1] for line in lines] == ["blocks/a.npz", "store.bin"]
    assert info["files"] == 2 and info["bytes"] == 7
    check = subprocess.run(["sha256sum", "-c", str(out)], cwd=data, capture_output=True, text=True)
    assert check.returncode == 0, check.stdout + check.stderr

    assert Path(info["files_list"]).read_text().splitlines() == ["blocks/a.npz", "store.bin"]

    # Only the chosen sub-paths travel when the root holds more than the training data.
    (data / "logs").mkdir()
    (data / "logs" / "probe.py").write_text("x = 1\n")
    only = watcher_mod.build_data_manifest(data, tmp_path / "only" / "MANIFEST.sha256", ["blocks"])
    assert only["files"] == 1
    assert (tmp_path / "only" / "MANIFEST.files").read_text() == "blocks/a.npz\n"
    with pytest.raises(ValueError, match="cannot include"):
        watcher_mod.build_data_manifest(data, tmp_path / "x.sha256", ["missing"])

    (data / "blocks" / "us_holdout_2024.npz").write_bytes(b"never read")
    with pytest.raises(ValueError, match="holdout_2024"):
        watcher_mod.build_data_manifest(data, tmp_path / "second.sha256")
    # ...but a holdout elsewhere is not even listed when only other sub-paths are shipped.
    (data / "blocks" / "us_holdout_2024.npz").rename(data / "logs" / "us_holdout_2024.npz")
    assert (
        watcher_mod.build_data_manifest(data, tmp_path / "third.sha256", ["blocks"])["files"] == 1
    )
    assert (
        watcher_mod.main(["data-manifest", "--data-root", str(data), "--out", str(tmp_path / "m")])
        == 2
    )


# ---------------------------------------------------------------------------
# 4. The in-VM bootstrap, driven locally with doubles (real rclone on a local alias remote)
# ---------------------------------------------------------------------------

RCLONE_BIN = shutil.which("rclone") or str(Path.home() / ".local" / "bin" / "rclone")
needs_rclone = pytest.mark.skipif(
    not Path(RCLONE_BIN).is_file(), reason="needs the rclone binary (see the runbook)"
)
DECOY_SECRET = "DECOY-RCLONE-TOKEN-9f8e7d6c5b4a"

FAKE_NVIDIA_SMI = r"""#!/bin/bash
query="$*"
if [[ "$query" == *"name,memory.total,compute_cap"* ]]; then
  name="${FAKE_GPU_NAME:-NVIDIA RTX PRO 6000 Blackwell Server Edition}"
  echo "$name, ${FAKE_GPU_MEM_MIB:-97887}, ${FAKE_GPU_CAP:-12.0}"
else
  echo "4321, 97887, 87"
fi
"""

FAKE_UV = r"""#!/bin/bash
echo "$*" >>"$FAKE_BIN_LOG/uv.calls"
case "${1:-}" in
  --version) echo "uv 0.12.21 (fake)" ;;
  sync)
    [[ -n "${FAKE_UV_SLEEP_S:-}" ]] && sleep "$FAKE_UV_SLEEP_S"
    mkdir -p "$UV_PROJECT_ENVIRONMENT/bin"
    echo "home = fake" >"$UV_PROJECT_ENVIRONMENT/pyvenv.cfg"
    cat >"$UV_PROJECT_ENVIRONMENT/bin/python" <<EOF
#!/bin/bash
# Test double of the project interpreter: the real Python, except for the CUDA-only check.
if [[ "\${2:-}" == "verify-env" ]]; then
  echo "\$*" >>"\$FAKE_BIN_LOG/verify_env.calls"
  out=""
  while [[ \$# -gt 0 ]]; do [[ "\$1" == "--out" ]] && out="\$2"; shift; done
  echo '{"ok": true, "checks": [], "double": true}' >"\$out"
  echo "ok   verify-env (test double)"
  exit 0
fi
exec "$FAKE_REAL_PYTHON" "\$@"
EOF
    chmod +x "$UV_PROJECT_ENVIRONMENT/bin/python"
    ;;
esac
exit 0
"""

FAKE_MPS = r"""#!/bin/bash
flag="$FAKE_BIN_LOG/mps.running"
if [[ "${1:-}" == "-d" ]]; then
  [[ "${FAKE_MPS_FAILS:-0}" == "1" ]] && exit 1
  touch "$flag"
  echo started >>"$FAKE_BIN_LOG/mps.calls"
  exit 0
fi
read -r command
echo "$command" >>"$FAKE_BIN_LOG/mps.calls"
[[ -f "$flag" ]] || exit 1
[[ "$command" == "quit" ]] && rm -f "$flag"
exit 0
"""

FAKE_CMAKE = r"""#!/bin/bash
echo "$*" >>"$FAKE_BIN_LOG/cmake.calls"
if [[ "${1:-}" == "--version" ]]; then
  echo "cmake version 3.28.3"
  exit 0
fi
if [[ "${1:-}" == "-S" ]]; then
  mkdir -p "$4"
  exit 0
fi
if [[ "${1:-}" == "--build" ]]; then
  if [[ "${FAKE_CMAKE_BUILD_FAILS:-0}" == "1" ]]; then
    echo "episodic_python.cpp:42:7: error: simulated compile failure"
    exit 1
  fi
  soabi="$("$FAKE_REAL_PYTHON" -c 'import sysconfig; print(sysconfig.get_config_var("SOABI"))')"
  echo fake-simulation >"$2/libmars_titan_simulation.so"
  echo fake-episodic >"$2/_episodic_native.$soabi.so"
  exit 0
fi
exit 2
"""

FAKE_LAUNCHER = r"""
import argparse, json, os, signal, sys, time

parser = argparse.ArgumentParser()
for flag in ("--node", "--hardware", "--data-root", "--out-root", "--campaign-id",
             "--relay-hours", "--workers", "--ccu-rate", "--ccu-budget"):
    parser.add_argument(flag)
args = parser.parse_args()
plan = json.load(open(os.environ["FAKE_LAUNCHER_PLAN"]))
run = os.path.join(args.out_root, args.campaign_id, args.node)
for sub in ("telemetry", "checkpoints", "npz"):
    os.makedirs(os.path.join(run, sub), exist_ok=True)


def write(path, value):
    with open(path + ".tmp", "w") as fh:
        json.dump(value, fh)
    os.replace(path + ".tmp", path)


progress_path = os.path.join(run, "checkpoints", "progress.json")
previous = json.load(open(progress_path))["sessions"] if os.path.exists(progress_path) else 0
session = previous + 1
cache = os.environ.get("TRITON_CACHE_DIR", "")
keys = ("NVIDIA_TF32_OVERRIDE", "TORCH_ALLOW_TF32_CUBLAS_OVERRIDE", "TRITON_CACHE_DIR",
        "TORCH_CUDA_ARCH_LIST", "CMAKE_CUDA_ARCHITECTURES", "MARS_TITAN_NATIVE_LIBRARY",
        "MARS_TITAN_EPISODIC_NATIVE", "PYTHONPATH", "CUDA_MPS_PIPE_DIRECTORY",
        "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")
write(os.path.join(run, "launch_record_%d.json" % session), {
    "argv": sys.argv[1:],
    "env": {key: os.environ.get(key) for key in keys},
    "resumed_sessions": previous,
    "triton_cache_before": sorted(os.listdir(cache)) if cache else None,
    "native_exists": os.path.isfile(os.environ.get("MARS_TITAN_NATIVE_LIBRARY", "/nonexistent")),
})
write(os.path.join(run, "status.json"), {"state": "running", "node": args.node})
if cache:
    with open(os.path.join(cache, "kernel_%d.cubin" % session), "w") as fh:
        fh.write("compiled in session %d" % session)
stopped = []
signal.signal(signal.SIGTERM, lambda *_: stopped.append(True))
deadline = time.time() + plan["duration_s"]
while time.time() < deadline and not stopped:
    with open(os.path.join(run, "receipts.jsonl"), "a") as fh:
        fh.write(json.dumps({"session": session, "t": time.time()}) + "\n")
    time.sleep(0.1)
write(progress_path, {"sessions": session})
if stopped and not plan.get("status_on_sigterm"):
    sys.exit(143)
write(os.path.join(run, "status.json"), {"state": plan["final_state"], "node": args.node})
sys.exit(plan.get("exit_code", 0))
"""

FAKE_NATIVE_BACKEND = r"""
import os


class _Module:
    abi_version = 1
    torch_version = "double"


def load_native(path=None):
    selected = path or os.environ["MARS_TITAN_EPISODIC_NATIVE"]
    with open(selected) as fh:
        if fh.read().strip() != "fake-episodic":
            raise ValueError("not the episodic module")
    return _Module()
"""

FAKE_NATIVE_RUNTIME = r"""
import os


def load_library(path=None):
    selected = path or os.environ["MARS_TITAN_NATIVE_LIBRARY"]
    with open(selected) as fh:
        if fh.read().strip() != "fake-simulation":
            raise ValueError("not the simulation library")
    return object()
"""


def _write_script(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    path.chmod(0o755)


class VmDouble:
    """A local stand-in for one Colab VM plus the Drive folder behind the rclone remote."""

    def __init__(self, tmp_path: Path, watcher_mod: Any) -> None:
        self.mod = watcher_mod
        self.tmp = tmp_path
        self.drive = tmp_path / "drive"
        self.remote_root = self.drive / "mars-titan-v13"
        self.bin = tmp_path / "vmbin"
        self.bin_log = tmp_path / "vmbin_log"
        self.bin_log.mkdir()
        self.plan = tmp_path / "launcher_plan.json"
        self.campaign = "c1"
        _write_script(self.bin / "nvidia-smi", FAKE_NVIDIA_SMI)
        _write_script(self.bin / "uv", FAKE_UV)
        _write_script(self.bin / "nvidia-cuda-mps-control", FAKE_MPS)
        _write_script(self.bin / "cmake", FAKE_CMAKE)
        self.conf_text = (
            f"[gdrive]\ntype = alias\nremote = {self.drive}\n\n"
            f"[decoy]\ntype = alias\nremote = /nonexistent\ndescription = {DECOY_SECRET}\n"
        )
        self._publish_code()
        self._publish_data()

    # -- what the operator uploads to Drive beforehand -----------------------
    def _publish_code(self) -> None:
        repo = self.tmp / "repo_src"
        (repo / "scripts").mkdir(parents=True)
        (repo / "native").mkdir()
        (repo / "src" / "mars_titan" / "memory").mkdir(parents=True)
        (repo / "src" / "mars_titan" / "simulation").mkdir(parents=True)
        (repo / "pyproject.toml").write_text("[project]\nname = 'double'\n")
        (repo / "uv.lock").write_text("version = 1\n")
        (repo / "native" / "CMakeLists.txt").write_text("project(double)\n")
        (repo / "scripts" / "run_family_campaign_v13_fp32.py").write_text(FAKE_LAUNCHER)
        for package in ("", "memory", "simulation"):
            (repo / "src" / "mars_titan" / package / "__init__.py").write_text("")
        (repo / "src" / "mars_titan" / "memory" / "native_backend.py").write_text(
            FAKE_NATIVE_BACKEND
        )
        (repo / "src" / "mars_titan" / "simulation" / "native_runtime.py").write_text(
            FAKE_NATIVE_RUNTIME
        )
        _git(repo, "init", "-q")
        _git(repo, "add", ".")
        _git(repo, "-c", "user.name=t", "-c", "user.email=t@example.invalid", "commit", "-qm", "x")
        self.code = self.mod.pack_code(repo, self.remote_root / "code", self.campaign)

    def _publish_data(self) -> None:
        import hashlib

        self.data_src = self.tmp / "dataset_v13_launch"
        chunk = self.data_src / "store" / "CN" / "modern" / "chunk_00000"
        block = self.data_src / "blocks" / "CN" / "quant40"
        chunk.mkdir(parents=True)
        block.mkdir(parents=True)
        (chunk / "prices.npy").write_bytes(b"prices" * 100)
        (chunk / "day_int.npy").write_bytes(b"days" * 50)
        (block / "features.npy").write_bytes(b"features" * 200)
        (block / "mask.npy").write_bytes(b"\x01" * 300)

        def digest(path: Path) -> str:
            return hashlib.sha256(path.read_bytes()).hexdigest()

        self.store_manifest = chunk.parent / "manifest.json"
        self.store_manifest.write_text(
            json.dumps(
                {
                    "schema": "session_store_v13",
                    "first_day": 13343,
                    "last_day": 19719,
                    "chunks": [
                        {
                            "dir": "chunk_00000",
                            "sha256": {
                                "prices.npy": digest(chunk / "prices.npy"),
                                "day_int.npy": digest(chunk / "day_int.npy"),
                            },
                        }
                    ],
                }
            )
        )
        self.block_manifest = block / "manifest.json"
        self.block_manifest.write_text(
            json.dumps(
                {
                    "schema_version": "v13_feature_block_1",
                    "dtype_features": "float32",
                    "max_session_epoch_day": 19720,
                    "files": {
                        name: {
                            "bytes": (block / name).stat().st_size,
                            "sha256": digest(block / name),
                        }
                        for name in ("features.npy", "mask.npy")
                    },
                }
            )
        )
        self.upload_data()

    def upload_data(self) -> None:
        """What the operator does on the DGX: manifest, then copy to the Drive folder."""
        target = self.remote_root / "data" / "dataset_v13_launch"
        if target.exists():
            shutil.rmtree(target)
        staging = self.tmp / "staging"
        self.mod.build_data_manifest(self.data_src, staging / "MANIFEST.sha256")
        shutil.copytree(self.data_src, target)
        shutil.copy(staging / "MANIFEST.sha256", target / "MANIFEST.sha256")

    # -- one VM ---------------------------------------------------------------
    def boot(self, name: str, relay_index: int, **env_lines: str) -> dict[str, Path]:
        root = self.tmp / name
        boot_dir = root / "content"
        boot_dir.mkdir(parents=True)
        values = {
            "V13_NODE": "f1",
            "V13_CAMPAIGN_ID": self.campaign,
            "V13_RELAY_INDEX": str(relay_index),
            "V13_DRIVE_REMOTE": "gdrive:mars-titan-v13",
            "V13_CCU_RATE": "13.08",
            "V13_CCU_BUDGET": "365.84",
        }
        values.update(env_lines)
        (boot_dir / "v13_node.env").write_text("".join(f"{k}={v}\n" for k, v in values.items()))
        (boot_dir / "v13_rclone.conf").write_text(self.conf_text)
        shutil.copy(BOOTSTRAP_PATH, boot_dir / "colab_g4_bootstrap_v13.sh")
        return {"root": root, "boot": boot_dir, "work": root / "work"}

    def env(self, vm: dict[str, Path], **overrides: str) -> dict[str, str]:
        stripped = {"MARS_TITAN_NATIVE_LIBRARY", "MARS_TITAN_EPISODIC_NATIVE"}
        env = {
            k: v for k, v in os.environ.items() if not k.startswith("V13_") and k not in stripped
        }
        env.update(
            PATH=f"{self.bin}:{env['PATH']}:{Path(RCLONE_BIN).parent}",
            V13_BOOT_DIR=str(vm["boot"]),
            V13_WORK=str(vm["work"]),
            V13_TICK_S="0.2",
            V13_FOLLOW_TICK_S="0.2",
            V13_HEARTBEAT_INTERVAL_S="1",
            V13_PUSH_INTERVAL_S="1",
            V13_PUSH_MIN_AGE_S="0",
            V13_FINAL_PUSH_RETRY_S="1",
            V13_SELF_UNASSIGN_DELAY_S="0",
            V13_STOP_GRACE_S="5",
            V13_MIN_DISK_GIB="1",
            V13_MIN_RAM_GIB="1",
            V13_MIN_CORES="1",
            V13_STEP_RETRIES="1",
            V13_DATA_STEP_RETRIES="1",
            FAKE_BIN_LOG=str(self.bin_log),
            FAKE_REAL_PYTHON=sys.executable,
            FAKE_LAUNCHER_PLAN=str(self.plan),
            CUDA_VISIBLE_DEVICES="",
        )
        env.update(overrides)
        return env

    def run(
        self, vm: dict[str, Path], command: str = "anchor", timeout: float = 600.0, **overrides: str
    ) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["bash", str(vm["boot"] / "colab_g4_bootstrap_v13.sh"), command],
            env=self.env(vm, **overrides),
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )

    def set_plan(self, **plan: Any) -> None:
        self.plan.write_text(json.dumps(plan))

    def heartbeat(self, vm: dict[str, Path]) -> dict[str, Any]:
        return json.loads((vm["work"] / "state" / "heartbeat.json").read_text())

    def remote_run(self) -> Path:
        return self.remote_root / "runs" / self.campaign / "f1"

    def calls(self, tool: str) -> list[str]:
        path = self.bin_log / f"{tool}.calls"
        return path.read_text().splitlines() if path.exists() else []


@pytest.fixture
def vmd(tmp_path: Path, watcher_mod: Any) -> VmDouble:
    return VmDouble(tmp_path, watcher_mod)


def _wait_for(predicate: Any, timeout: float = 30.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.1)
    raise AssertionError("condition not met in time")


def test_bootstrap_script_is_valid_bash_and_shellcheck_clean() -> None:
    assert subprocess.run(["bash", "-n", str(BOOTSTRAP_PATH)], check=False).returncode == 0
    shellcheck = shutil.which("shellcheck")
    if shellcheck:
        out = subprocess.run(
            [shellcheck, "-S", "warning", str(BOOTSTRAP_PATH)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert out.returncode == 0, out.stdout
    text = BOOTSTRAP_PATH.read_text()
    assert "b00f00b3266c3764413afe599d3ec316f6f43b3e0ea8a0bc1d186d2133e46df7" in text  # rclone
    assert "23f02075b652bb1df64178cfae41b5caf160822e720e2663568f3f5d63bc52c0" in text  # uv
    assert "drive.mount" not in text and "/content/drive" not in text  # never a mounted Drive


@needs_rclone
def test_bootstrap_first_session_relay_and_resume_end_to_end(vmd: VmDouble) -> None:
    # --- session 1: runs until the launcher reports relay_timeout ---------------------------
    vmd.set_plan(duration_s=2.5, final_state="relay_timeout")
    vm1 = vmd.boot("vm1", relay_index=1)
    first = vmd.run(vm1)
    assert first.returncode == 0, first.stdout[-3000:] + first.stderr[-2000:]
    hb = vmd.heartbeat(vm1)
    assert hb["schema"] == "colab_g4_v13_heartbeat/1"
    assert (hb["phase"], hb["launcher_state"], hb["final_push_ok"]) == (
        "finished",
        "relay_timeout",
        True,
    )
    assert hb["node"] == "f1" and hb["relay_index"] == 1 and hb["mps_active"] is False
    assert hb["gpu_mem_total_mib"] == 97887 and hb["push_seq"] >= 1

    run = vmd.remote_run()
    marker = json.loads((run / "_SYNC_OK.json").read_text())
    assert marker["final"] is True and marker["launcher_state"] == "relay_timeout"
    assert marker["relay_index"] == 1 and marker["seq"] == hb["push_seq"]
    listed = {entry["path"] for entry in marker["files"]}
    assert {"status.json", "receipts.jsonl", "checkpoints/progress.json"} <= listed
    for rel in listed:
        assert (run / rel).is_file(), rel
    assert not list(run.rglob("*.uploading"))
    assert json.loads((run / "_LEASE.json").read_text())["relay_index"] == 1
    assert (run / "_logs" / "relay_1" / "bootstrap.log").is_file()

    record = json.loads((vm1["work"] / "runs" / "c1" / "f1" / "launch_record_1.json").read_text())
    argv = record["argv"]
    data_root = str(vm1["work"] / "data" / "dataset_v13_launch")
    assert argv[:10] == [
        "--node", "f1", "--hardware", "rtx_pro_6000", "--data-root", data_root,
        "--out-root", str(vm1["work"] / "runs"), "--campaign-id", "c1",
    ]  # fmt: skip
    assert argv[10] == "--relay-hours" and 22.4 < float(argv[11]) <= 22.5
    assert argv[12:] == ["--ccu-rate", "13.08", "--ccu-budget", "365.84"]
    env = record["env"]
    assert env["NVIDIA_TF32_OVERRIDE"] == "0" and env["TORCH_ALLOW_TF32_CUBLAS_OVERRIDE"] is None
    assert env["TORCH_CUDA_ARCH_LIST"] == "12.0" and env["CMAKE_CUDA_ARCHITECTURES"] == "120"
    assert env["TRITON_CACHE_DIR"] == str(vm1["work"] / "kernels" / "triton")
    assert record["native_exists"] is True
    assert "_episodic_native." in env["MARS_TITAN_EPISODIC_NATIVE"]
    assert env["CUDA_MPS_PIPE_DIRECTORY"] == "/tmp/nvidia-mps"
    assert record["resumed_sessions"] == 0 and record["triton_cache_before"] == []

    # Data landed on local disk and was verified against both kinds of manifest.
    verify = json.loads((vm1["work"] / "state" / "data_verify.json").read_text())
    assert verify["ok"] is True and verify["files"] == 6
    assert verify["covered_by_dataset_manifests"] == 4

    # Kernels: built once, saved to Drive; MPS started and stopped; credential removed.
    assert any(c.startswith("--build") for c in vmd.calls("cmake"))
    configure = next(c for c in vmd.calls("cmake") if c.startswith("-S"))
    for expected in (
        "-G Ninja",
        "-DCMAKE_BUILD_TYPE=Release",
        "-DMARS_TITAN_BUILD_EPISODIC_PYTHON=ON",
        "-DMARS_TITAN_BUILD_SIMULATION=ON",
        f"-DMARS_TITAN_TORCH_ENVIRONMENT={vm1['work'] / 'venv'}",
        "-DCMAKE_CUDA_ARCHITECTURES=120",
    ):
        assert expected in configure
    assert len(list((vmd.remote_root / "kernels" / "native").glob("sm_120-*.tar.gz"))) == 1
    assert len(list((vmd.remote_root / "kernels" / "triton").glob("sm_120-*-f1.tar.gz"))) == 1
    assert "started" in vmd.calls("mps") and vmd.calls("mps")[-1] == "quit"
    assert not (vmd.bin_log / "mps.running").exists()
    assert not (vm1["work"] / "secrets" / "rclone.conf").exists()
    assert not (vm1["boot"] / "v13_rclone.conf").exists()
    leaks = [
        str(p)
        for p in list(vm1["root"].rglob("*")) + list(vmd.remote_root.rglob("*"))
        if p.is_file() and DECOY_SECRET in p.read_text(errors="replace")
    ]
    assert leaks == [] and DECOY_SECRET not in first.stdout + first.stderr

    # --- same VM again: nothing is repeated ---------------------------------------------------
    uv_calls, cmake_calls = len(vmd.calls("uv")), len(vmd.calls("cmake"))
    again = vmd.run(vm1)
    assert again.returncode == 0, again.stdout[-2000:]
    assert len(vmd.calls("uv")) == uv_calls and len(vmd.calls("cmake")) == cmake_calls
    assert not (vm1["work"] / "runs" / "c1" / "f1" / "launch_record_2.json").exists()

    # --- session 2 on a brand new VM: restores, resumes and completes -------------------------
    vmd.set_plan(duration_s=1.0, final_state="campaign_complete")
    vm2 = vmd.boot("vm2", relay_index=2)
    second = vmd.run(vm2)
    assert second.returncode == 0, second.stdout[-3000:] + second.stderr[-2000:]
    hb2 = vmd.heartbeat(vm2)
    assert (hb2["phase"], hb2["launcher_state"], hb2["relay_index"]) == ("finished", "completed", 2)
    record2 = json.loads((vm2["work"] / "runs" / "c1" / "f1" / "launch_record_2.json").read_text())
    assert record2["resumed_sessions"] == 1  # the checkpoint of session 1 was restored
    assert record2["triton_cache_before"] == ["kernel_1.cubin"]  # no recompilation
    assert record2["native_exists"] is True
    assert len(vmd.calls("cmake")) == cmake_calls  # the native library came from Drive
    marker2 = json.loads((run / "_SYNC_OK.json").read_text())
    assert marker2["final"] is True and marker2["launcher_state"] == "completed"
    assert marker2["relay_index"] == 2 and marker2["seq"] > marker["seq"]
    lines = (run / "receipts.jsonl").read_text().splitlines()
    assert {json.loads(line)["session"] for line in lines} == {1, 2}


@needs_rclone
@pytest.mark.parametrize(
    ("overrides", "needle"),
    [
        (
            {"FAKE_GPU_NAME": "Tesla T4", "FAKE_GPU_CAP": "7.5", "FAKE_GPU_MEM_MIB": "15360"},
            "Tesla T4",
        ),
        ({"FAKE_GPU_CAP": "12.1"}, "compute capability"),
        ({"FAKE_GPU_MEM_MIB": "49140"}, "VRAM"),
    ],
)
def test_bootstrap_fails_closed_on_the_wrong_gpu(
    vmd: VmDouble, overrides: dict[str, str], needle: str
) -> None:
    vmd.set_plan(duration_s=1.0, final_state="completed")
    vm = vmd.boot("vm", relay_index=1)
    out = vmd.run(vm, **overrides)
    assert out.returncode == 3
    hb = vmd.heartbeat(vm)
    assert hb["phase"] == "failed" and hb["step"] == "gpu_check"
    assert "GPU check failed" in hb["error"] and needle in hb["error"]
    assert not (vm["boot"] / "v13_rclone.conf").exists()  # the credential never outlives a failure
    assert not (vm["work"] / "secrets" / "rclone.conf").exists()
    assert not (vm["work"] / "state" / "launch_epoch").exists()
    assert vmd.calls("uv") == []  # nothing heavy happens on the wrong machine


@needs_rclone
def test_bootstrap_prepare_ticker_emits_heartbeats_during_slow_step(vmd: VmDouble) -> None:
    vmd.set_plan(duration_s=0.5, final_state="completed")
    vm = vmd.boot("vm_ticker", relay_index=1)
    out = vmd.run(
        vm,
        command="prepare",
        V13_HEARTBEAT_INTERVAL_S="1",
        FAKE_UV_SLEEP_S="2.5",
    )
    assert out.returncode == 0, out.stdout[-2000:] + out.stderr[-2000:]
    assert "phase=preparing step=env" in out.stdout
    hb = vmd.heartbeat(vm)
    assert hb["phase"] == "preparing" and hb["step"] == "ready"


@needs_rclone
def test_bootstrap_exports_bounded_worker_cpu_thread_caps(
    vmd: VmDouble, monkeypatch: pytest.MonkeyPatch
) -> None:
    for var in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        monkeypatch.delenv(var, raising=False)
    fake_nproc = vmd.bin / "nproc"
    fake_nproc.write_text('#!/usr/bin/env bash\necho "${FAKE_NPROC:-48}"\n', encoding="utf-8")
    fake_nproc.chmod(0o755)
    vmd.set_plan(duration_s=0.4, final_state="completed")

    # 48 vCPU / 8 workers -> 6 threads per worker (at upper clamp 6)
    vm1 = vmd.boot("vm_thr1", relay_index=1)
    out1 = vmd.run(vm1, V13_WORKERS="8", FAKE_NPROC="48")
    assert out1.returncode == 0, out1.stdout[-2000:] + out1.stderr[-2000:]
    env1 = json.loads((vm1["work"] / "runs" / "c1" / "f1" / "launch_record_1.json").read_text())[
        "env"
    ]
    for var in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        assert env1[var] == "6", f"{var}={env1[var]!r}"

    # 32 vCPU / 8 workers -> 4 threads per worker; explicit OMP override preserved
    vm2 = vmd.boot("vm_thr2", relay_index=2)
    out2 = vmd.run(
        vm2,
        V13_LAUNCHER_EXTRA_ARGS="--workers=8",
        FAKE_NPROC="32",
        OMP_NUM_THREADS="3",
    )
    assert out2.returncode == 0, out2.stdout[-2000:] + out2.stderr[-2000:]
    env2 = json.loads((vm2["work"] / "runs" / "c1" / "f1" / "launch_record_2.json").read_text())[
        "env"
    ]
    assert env2["OMP_NUM_THREADS"] == "3"
    for var in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        assert env2[var] == "4", f"{var}={env2[var]!r}"

    # 12 vCPU / 8 workers -> clamped to lower bound 2
    vm3 = vmd.boot("vm_thr3", relay_index=3)
    out3 = vmd.run(vm3, V13_WORKERS="8", FAKE_NPROC="12")
    assert out3.returncode == 0, out3.stdout[-2000:] + out3.stderr[-2000:]
    env3 = json.loads((vm3["work"] / "runs" / "c1" / "f1" / "launch_record_3.json").read_text())[
        "env"
    ]
    for var in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        assert env3[var] == "2", f"{var}={env3[var]!r}"


@needs_rclone
def test_bootstrap_refuses_data_that_does_not_match_its_manifests(vmd: VmDouble) -> None:
    vmd.set_plan(duration_s=1.0, final_state="completed")
    remote_data = vmd.remote_root / "data" / "dataset_v13_launch"

    # 1. A file altered on Drive after the manifest was made.
    target = remote_data / "blocks" / "CN" / "quant40" / "features.npy"
    original = target.read_bytes()
    target.write_bytes(original[:-1] + b"X")
    vm = vmd.boot("vm_a", relay_index=1)
    out = vmd.run(vm)
    assert out.returncode == 3
    hb = vmd.heartbeat(vm)
    assert hb["phase"] == "failed" and hb["step"] == "data"
    assert "verification failed" in hb["error"]
    report = json.loads((vm["work"] / "state" / "data_verify.json").read_text())
    assert report["ok"] is False
    assert any("MANIFEST.sha256" in p and "features.npy" in p for p in report["problems"])
    assert any("dataset manifest" in p and "features.npy" in p for p in report["problems"])
    assert not (vm["work"] / "state" / "launch_epoch").exists()
    target.write_bytes(original)

    # 2. The dataset's own manifest says the store reaches 2024-01-01: sealed, refuse.
    manifest = json.loads(vmd.store_manifest.read_text())
    manifest["last_day"] = 19723
    vmd.store_manifest.write_text(json.dumps(manifest))
    vmd.upload_data()
    vm = vmd.boot("vm_b", relay_index=1)
    out = vmd.run(vm)
    assert out.returncode == 3
    assert "last_day=19723" in json.dumps(
        json.loads((vm["work"] / "state" / "data_verify.json").read_text())["problems"]
    )

    # 3. A manifest that names a holdout path is rejected before anything is downloaded.
    listing = remote_data / "MANIFEST.sha256"
    listing.write_text(listing.read_text() + "0" * 64 + "  store/CN/us_holdout_2024.npy\n")
    vm = vmd.boot("vm_c", relay_index=1)
    out = vmd.run(vm)
    assert out.returncode == 3
    hb = vmd.heartbeat(vm)
    assert hb["step"] == "data" and "holdout_2024" in hb["error"]
    assert not (vm["work"] / "data" / "dataset_v13_launch" / "store").exists()


@needs_rclone
def test_bootstrap_native_build_failure_is_loud_and_blocks_the_launch(vmd: VmDouble) -> None:
    vmd.set_plan(duration_s=1.0, final_state="completed")
    vm = vmd.boot("vm", relay_index=1)
    out = vmd.run(vm, FAKE_CMAKE_BUILD_FAILS="1")
    assert out.returncode == 3
    hb = vmd.heartbeat(vm)
    assert hb["phase"] == "failed" and hb["step"] == "native"
    assert "native build FAILED" in hb["error"] and "simulated compile failure" in hb["error"]
    assert "native build FAILED" in out.stdout
    assert not (vm["work"] / "state" / "launch_epoch").exists()
    assert not (vmd.remote_root / "kernels" / "native").exists()
    # An explicit opt-out leaves the decision to the launcher's own kernel gate.
    vm2 = vmd.boot("vm2", relay_index=2)
    out = vmd.run(vm2, FAKE_CMAKE_BUILD_FAILS="1", V13_NATIVE="skip")
    assert out.returncode == 0, out.stdout[-2000:]
    record = json.loads((vm2["work"] / "runs" / "c1" / "f1" / "launch_record_1.json").read_text())
    assert record["env"]["MARS_TITAN_NATIVE_LIBRARY"] is None


@needs_rclone
def test_bootstrap_stop_request_ends_the_launcher_and_commits_the_results(vmd: VmDouble) -> None:
    vmd.set_plan(duration_s=600.0, final_state="completed")
    vm = vmd.boot("vm", relay_index=1)
    proc = subprocess.Popen(
        ["bash", str(vm["boot"] / "colab_g4_bootstrap_v13.sh"), "anchor"],
        env=vmd.env(vm),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    try:
        heartbeat = vm["work"] / "state" / "heartbeat.json"
        _wait_for(
            lambda: heartbeat.exists() and vmd.heartbeat(vm)["phase"] == "running", timeout=300
        )
        _wait_for(lambda: (vmd.remote_run() / "_SYNC_OK.json").exists(), timeout=300)
        periodic = json.loads((vmd.remote_run() / "_SYNC_OK.json").read_text())
        assert periodic["final"] is False and periodic["launcher_state"] == "running"
        (vm["boot"] / "v13_stop_request").write_text("budget\n")  # what the watcher uploads
        out, _ = proc.communicate(timeout=300)
    finally:
        if proc.poll() is None:
            proc.kill()
    assert proc.returncode == 0, out[-3000:]
    hb = vmd.heartbeat(vm)
    assert (hb["phase"], hb["launcher_state"], hb["stop_requested"]) == (
        "finished",
        "stopped",
        True,
    )
    assert hb["launcher_exit_code"] == 143 and hb["final_push_ok"] is True
    final = json.loads((vmd.remote_run() / "_SYNC_OK.json").read_text())
    assert final["final"] is True and final["launcher_state"] == "stopped"
    assert (vmd.remote_run() / "checkpoints" / "progress.json").is_file()
    pid = int((vm["work"] / "state" / "launcher.pid").read_text())
    assert not _pid_alive(pid)


@needs_rclone
def test_bootstrap_is_fenced_by_a_newer_relay(vmd: VmDouble) -> None:
    # At start: Drive already belongs to relay 5.
    lease = vmd.remote_run() / "_LEASE.json"
    lease.parent.mkdir(parents=True)
    lease.write_text(json.dumps({"relay_index": 5}))
    vmd.set_plan(duration_s=600.0, final_state="completed")
    vm = vmd.boot("vm_old", relay_index=2)
    out = vmd.run(vm)
    assert out.returncode == 4
    assert vmd.heartbeat(vm)["phase"] == "fenced"
    assert not (vm["work"] / "state" / "launch_epoch").exists()
    assert json.loads(lease.read_text())["relay_index"] == 5

    # While running: a newer relay takes the lease, the old launcher is killed, nothing is pushed.
    vm = vmd.boot("vm_live", relay_index=6)
    proc = subprocess.Popen(
        ["bash", str(vm["boot"] / "colab_g4_bootstrap_v13.sh"), "anchor"],
        env=vmd.env(vm),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    try:
        heartbeat = vm["work"] / "state" / "heartbeat.json"
        _wait_for(
            lambda: heartbeat.exists() and vmd.heartbeat(vm)["phase"] == "running", timeout=300
        )
        lease.write_text(json.dumps({"relay_index": 7}))
        out_text, _ = proc.communicate(timeout=300)
    finally:
        if proc.poll() is None:
            proc.kill()
    assert proc.returncode == 3, out_text[-2000:]
    assert vmd.heartbeat(vm)["phase"] == "fenced"
    assert not _pid_alive(int((vm["work"] / "state" / "launcher.pid").read_text()))
    assert not (vm["work"] / "secrets" / "rclone.conf").exists()


@needs_rclone
def test_bootstrap_relay_hours_count_from_the_session_start(vmd: VmDouble) -> None:
    vmd.set_plan(duration_s=0.5, final_state="relay_timeout")
    started = int(time.time()) - 3600
    vm = vmd.boot("vm", relay_index=1, V13_SESSION_START_EPOCH=str(started), V13_WORKERS="5")
    out = vmd.run(vm)
    assert out.returncode == 0, out.stdout[-2000:]
    argv = json.loads((vm["work"] / "runs" / "c1" / "f1" / "launch_record_1.json").read_text())[
        "argv"
    ]
    hours = float(argv[argv.index("--relay-hours") + 1])
    assert 21.4 < hours <= 21.5  # 22.5 h minus the hour already spent
    assert argv[argv.index("--workers") + 1] == "5"
    assert vmd.heartbeat(vm)["session_start_epoch"] == started

    # A session with no useful time left hands over without launching anything.
    late = int(time.time()) - int(22.4 * 3600)
    vm = vmd.boot("vm_late", relay_index=2, V13_SESSION_START_EPOCH=str(late))
    out = vmd.run(vm)
    assert out.returncode == 0, out.stdout[-2000:]
    hb = vmd.heartbeat(vm)
    assert (hb["phase"], hb["launcher_state"]) == ("finished", "relay_timeout")
    assert not (vm["work"] / "runs" / "c1" / "f1" / "launch_record_2.json").exists()
    assert not (vm["work"] / "secrets" / "rclone.conf").exists()


def _tools(tmp_path: Path) -> Path:
    """Extract the embedded Python helpers of the bootstrap script."""
    text = BOOTSTRAP_PATH.read_text()
    body = text.split("<<'PYTOOLS'\n", 1)[1].split("\nPYTOOLS\n", 1)[0]
    path = tmp_path / "v13_tools.py"
    path.write_text(body + "\n")
    return path


def _tool(tools: Path, *args: str, env: dict[str, str] | None = None) -> Any:
    return subprocess.run(
        [sys.executable, str(tools), *args],
        capture_output=True,
        text=True,
        check=False,
        env={**os.environ, **(env or {})},
    )


def test_embedded_tools_compile_and_lint_clean(tmp_path: Path) -> None:
    tools = _tools(tmp_path)
    compile(tools.read_text(), str(tools), "exec")
    ruff = shutil.which("ruff") or str(Path.home() / ".local" / "bin" / "ruff")
    if Path(ruff).is_file():
        out = subprocess.run(
            [ruff, "check", "--select", "E9,F", "--no-cache", str(tools)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert out.returncode == 0, out.stdout


def test_push_snapshot_defers_files_being_written_and_never_ships_partials(tmp_path: Path) -> None:
    tools = _tools(tmp_path)
    run = tmp_path / "run"
    (run / "checkpoints").mkdir(parents=True)
    (run / "telemetry").mkdir()
    old = time.time() - 600
    for rel, body in {
        "status.json": "{}",
        "checkpoints/old.pt": "old checkpoint",
        "checkpoints/fresh.pt": "being written",
        "checkpoints/rewritten.pt": "new bytes, old copy is on Drive",
        "checkpoints/half.pt.tmp": "partial",
        "telemetry/steps-000001.jsonl.gz": "gz",
        "receipts.jsonl": "{}\n",
        "STOP": "the launcher's own stop flag",
    }.items():
        (run / rel).write_text(body)
    for rel in ("status.json", "checkpoints/old.pt", "STOP"):
        os.utime(run / rel, (old, old))
    previous = tmp_path / "previous.json"
    previous.write_text(json.dumps({"files": [{"path": "checkpoints/rewritten.pt", "size": 5}]}))
    common = ["--previous", str(previous), "--transfer", str(tmp_path / "t.txt"),
              "--marker", str(tmp_path / "m.json"), "--seq", "7"]  # fmt: skip
    out = _tool(tools, "snapshot", str(run), *common, "--min-age", "60", env={"HB_NODE": "f1"})
    assert out.returncode == 0, out.stderr
    transfer = sorted((tmp_path / "t.txt").read_text().splitlines())
    # Old files and append-only logs travel; young checkpoints and partials do not.
    assert transfer == [
        "checkpoints/old.pt", "receipts.jsonl", "status.json", "telemetry/steps-000001.jsonl.gz",
    ]  # fmt: skip
    marker = json.loads((tmp_path / "m.json").read_text())
    committed = {entry["path"]: entry["size"] for entry in marker["files"]}
    assert committed["checkpoints/rewritten.pt"] == 5  # the committed copy stays committed
    assert "checkpoints/fresh.pt" not in committed and "checkpoints/half.pt.tmp" not in committed
    assert "STOP" not in committed and "STOP" not in transfer
    assert marker["seq"] == 7 and marker["final"] is False and marker["node"] == "f1"

    out = _tool(tools, "snapshot", str(run), *common, "--min-age", "0", "--final", "1",
                "--launcher-state", "completed")  # fmt: skip
    final = json.loads((tmp_path / "m.json").read_text())
    names = [entry["path"] for entry in final["files"]]
    assert "checkpoints/fresh.pt" in names and "checkpoints/half.pt.tmp" not in names
    assert final["final"] is True and final["launcher_state"] == "completed"

    (run / "npz").mkdir()
    (run / "npz" / "cn_holdout_2024.npz").write_text("never")
    out = _tool(tools, "snapshot", str(run), *common)
    assert out.returncode != 0 and "holdout_2024" in out.stderr


def test_launcher_states_are_normalised_and_stale_status_is_ignored(tmp_path: Path) -> None:
    tools = _tools(tmp_path)
    run = tmp_path / "run"
    run.mkdir()
    status = run / "status.json"
    launch = time.time() - 10

    def state_of(document: dict[str, Any]) -> str:
        status.write_text(json.dumps(document))
        return _tool(tools, "status-state", str(status), str(launch)).stdout.strip()

    # The final states the real launcher writes (campaign_v13/launcher.py), plus older names.
    expected = {
        "running": "running",
        "campaign_complete": "completed",
        "relay_complete": "relay_timeout",
        "workers_failed": "failed",
        "stopped_with_open_jobs": "failed",
        "relay_timeout": "relay_timeout",
        "completed": "completed",
        "failed": "failed",
        "something_new": "unknown",
    }
    for raw, normalised in expected.items():
        assert state_of({"state": raw}) == normalised, raw
    # A relay caused by the launcher's own CCU budget must not start another session.
    ccu = {"state": "relay_complete", "budget": {"stop_reason": "ccu_budget"}}
    assert state_of(ccu) == "budget_exhausted"
    deadline = {"state": "relay_complete", "budget": {"stop_reason": "relay_deadline"}}
    assert state_of(deadline) == "relay_timeout"

    # A status.json restored from the previous relay is older than this launch: not ours.
    os.utime(status, (launch - 3600, launch - 3600))
    assert _tool(tools, "status-state", str(status), str(launch)).stdout.strip() == "stale"
    assert _tool(tools, "status-state", str(run / "nope.json"), "0").stdout.strip() == "none"
    # A --dry-run launcher reports under dry_run/ and leaves the real status untouched.
    (run / "dry_run").mkdir()
    (run / "dry_run" / "status.json").write_text(json.dumps({"state": "dry_run_complete"}))
    assert _tool(tools, "status-state", str(status), str(launch)).stdout.strip() == "completed"


def test_universe_index_must_end_before_2024(tmp_path: Path) -> None:
    np = pytest.importorskip("numpy")
    tools = _tools(tmp_path)
    data = tmp_path / "data" / "US"
    data.mkdir(parents=True)
    np.savez(data / "universe_index_US.npz", session_epochs=np.array([10959, 19720]))
    out = _tool(tools, "check-epochs", str(tmp_path / "data"))
    assert out.returncode == 0 and json.loads(out.stdout)["checked"][0]["max_epoch_day"] == 19720
    np.savez(data / "universe_index_US.npz", session_epochs=np.array([10959, 19723]))
    out = _tool(tools, "check-epochs", str(tmp_path / "data"))
    assert out.returncode == 1 and json.loads(out.stdout)["violations"] == [
        "US/universe_index_US.npz"
    ]


def test_environment_verification_fails_closed_without_the_target_gpu(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    tools = _tools(tmp_path)
    report = tmp_path / "verify.json"
    out = _tool(
        tools,
        "verify-env",
        "--out",
        str(report),
        env={"CUDA_VISIBLE_DEVICES": "", "NVIDIA_TF32_OVERRIDE": "0", "OMP_NUM_THREADS": "2"},
    )
    assert out.returncode == 1, out.stdout + out.stderr
    result = json.loads(report.read_text())
    checks = {entry["name"]: entry for entry in result["checks"]}
    assert result["ok"] is False and checks["cuda_available"]["ok"] is False
    # Everything that does not need the GPU is really exercised here.
    for name in ("default_dtype_float32", "tf32_flags_off", "nvidia_tf32_override_0",
                 "torch_tf32_env_off", "autocast_disabled", "matmul_dtype_float32",
                 "matmul_fp32_exact"):  # fmt: skip
        assert checks[name]["ok"] is True, checks[name]
    assert float(checks["matmul_fp32_exact"]["detail"].split()[2]) < 1e-5
    # TF32 left enabled by the environment is caught.
    out = _tool(tools, "verify-env", "--out", str(report),
                env={"CUDA_VISIBLE_DEVICES": "", "NVIDIA_TF32_OVERRIDE": "1",
                     "TORCH_ALLOW_TF32_CUBLAS_OVERRIDE": "1", "OMP_NUM_THREADS": "2"})  # fmt: skip
    bad = {entry["name"]: entry["ok"] for entry in json.loads(report.read_text())["checks"]}
    assert bad["nvidia_tf32_override_0"] is False and bad["torch_tf32_env_off"] is False


# ---------------------------------------------------------------------------
# 5. The five thin notebooks
# ---------------------------------------------------------------------------


def test_notebooks_on_disk_are_current_valid_and_clean(notebook_mod: Any) -> None:
    assert notebook_mod.main(["--check"]) == 0  # generated files are never stale
    assert set(notebook_mod.FAMILIES) == set(FAMILIES)
    for node, suffix in FAMILIES.items():
        path = NOTEBOOK_DIR / f"colab_g4_v13_{suffix}.ipynb"
        assert notebook_mod.notebook_path(node) == path
        text = path.read_text(encoding="utf-8")
        nb = json.loads(text)
        assert nb["nbformat"] == 4 and nb["nbformat_minor"] >= 5
        ids = [cell["id"] for cell in nb["cells"]]
        assert len(set(ids)) == len(ids)
        code = [cell for cell in nb["cells"] if cell["cell_type"] == "code"]
        assert len(code) == 7 and nb["cells"][0]["cell_type"] == "markdown"
        for index, cell in enumerate(code):
            source = "".join(cell["source"])
            assert cell["outputs"] == [] and cell["execution_count"] is None
            assert source.startswith(f"# @title {index}."), source[:40]
            compile(source, f"{path.name}:cell{index}", "exec")  # plain Python: colab exec runs it
            assert not any(line.lstrip().startswith(("!", "%")) for line in source.splitlines())
        assert f'NODE = "{node}"' in "".join(code[1]["source"])
        for forbidden in (
            "/home/gpic",
            "holdout_2024",
            "drive.mount",
            "refresh_token",
            "client_secret",
        ):
            assert forbidden not in text, forbidden
        titles = [("".join(cell["source"]).splitlines()[0]) for cell in code]
        assert "Configuración" in titles[1] and "Arranque" in titles[2]
        assert "no bloquea" in titles[3] and "Kernels" in titles[4]
        assert "Seguimiento en vivo" in titles[5] and "Recibos" in titles[6]


def _monitor_namespace(notebook_mod: Any, monkeypatch: pytest.MonkeyPatch, root: Path) -> dict:
    monkeypatch.setenv("V13_WORK", str(root / "work"))
    monkeypatch.setenv("V13_BOOT_DIR", str(root / "content"))
    (root / "content").mkdir(parents=True, exist_ok=True)
    namespace: dict[str, Any] = {}
    exec(compile(notebook_mod.MONITOR_SOURCE, "monitor", "exec"), namespace)
    return namespace


def test_monitor_reads_the_launcher_telemetry_receipts_and_kernel_table(
    notebook_mod: Any,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    ns = _monitor_namespace(notebook_mod, monkeypatch, tmp_path)
    settings, written = ns["write_env_file"](
        {"V13_NODE": "f3", "V13_CAMPAIGN_ID": "c9", "V13_WORKERS": ""}
    )
    assert written and settings == {"V13_NODE": "f3", "V13_CAMPAIGN_ID": "c9"}
    # A second call never overwrites what the watcher uploaded.
    assert ns["write_env_file"]({"V13_NODE": "f1"}) == (settings, False)
    run = Path(ns["run_dir"](settings))
    assert run == tmp_path / "work" / "runs" / "c9" / "f3"
    (run / "telemetry").mkdir(parents=True)
    (tmp_path / "work" / "state").mkdir()

    # Records with the field names the campaign telemetry really writes (kind=step / kind=host).
    steps = [
        {
            "kind": "step", "ts": 1000.0 + 60 * i, "job_id": "V12_5_CN", "global_step": 50 * i,
            "loss": {"total": 1.0 / (i + 1), "ic": 0.1}, "grad_norm": 2.0 - 0.1 * i,
            "preclip_norm_max": 3.0, "update_ratio": 1e-3, "vram_alloc_mb": 40000.0 + i,
            "grad_norm_blocks": {"encoders": 0.5}, "val_score": 0.01 * i, "nonfinite": {"loss": 0},
        }
        for i in range(5)
    ]  # fmt: skip
    hosts = [
        {"kind": "host", "ts": 1000.0 + 20 * i, "pid": 7, "gpu_mem_used_mib": 61000.0 + i,
         "gpu_util_pct": 97.0, "host_ram_avail_gib": 80.0}
        for i in range(3)
    ]  # fmt: skip
    for name, rows in (("w0-steps-000001", steps[:3]), ("w0-steps-000002", steps[3:]),
                       ("w0-host-000001", hosts)):  # fmt: skip
        with gzip.open(run / "telemetry" / f"{name}.jsonl.gz", "wt", encoding="utf-8") as fh:
            fh.write("".join(json.dumps(row) + "\n" for row in rows))
    (run / "telemetry" / "w0-steps-000003.jsonl.gz").write_bytes(b"\x1f\x8b broken part")

    records = ns["read_telemetry"](str(run / "telemetry"))
    assert len(records) == 8 and records[0]["_stream"] in ("w0-steps", "w0-host")
    series = ns["collect_series"](records)
    assert [v for _x, v in series["loss"]["V12_5_CN loss.total"]] == [1.0, 0.5, 1 / 3, 0.25, 0.2]
    assert series["grad"]["V12_5_CN grad_norm"][-1][1] == pytest.approx(1.6)
    assert "V12_5_CN grad_norm_blocks.encoders" not in series["grad"]
    assert series["val"]["V12_5_CN val_score"][-1] == (
        pytest.approx(240 / 3600),
        pytest.approx(0.04),
    )
    assert series["vram"]["V12_5_CN vram_alloc_mb"][-1][1] == 40004.0
    assert series["vram"]["w0-host gpu_mem_used_mib"][0] == (0.0, 61000.0)

    # The kernel gate document the launcher writes per worker (worker.py / kernel_gate.py).
    gate = {
        "worker": "w0", "job_id": "V12_5_CN", "hardware": "rtx_pro_6000", "policy": "measured",
        "shape": {"n": 810, "d": 512}, "ok": False, "blocking": ["k7_residual_add_rmsnorm"],
        "table": [
            {"kernel": "k6_rmsnorm_fp32", "active": True, "status": "active", "expected": True,
             "parity_ok": True, "max_abs_error": 0.0, "rel_l2_error": 0.0, "speedup": 3.2,
             "ms_reference": 1.0, "ms_fused": 0.31, "reason": None},
            {"kernel": "k7_residual_add_rmsnorm", "active": False, "status": "fallback",
             "expected": True, "parity_ok": None, "max_abs_error": None, "speedup": None,
             "reason": "never launched"},
        ],
        "runtime": {},
    }  # fmt: skip
    (run / "kernels").mkdir()
    (run / "kernels" / "w0.json").write_text(json.dumps(gate))
    (run / "status.json").write_text(
        json.dumps(
            {
                "state": "running",
                "queue": {"counts": {"done": 2, "running": 1}},
                "preflight": [{"name": "session_store_v13", "ok": True, "detail": "7 chunks"}],
                "kernel_tables": [gate],
            }
        )
    )
    receipts = [
        {"job": {"model_id": "V12_5", "market": "CN"}, "status": "done", "epochs_run": 12,
         "best_val_score": 0.031, "stop_reason": "plateau", "worker": "w0",
         "checkpoint": {"sha256": "ab" * 32}, "kernels": {"table": gate["table"], "runtime": {}}},
    ]  # fmt: skip
    (run / "receipts.jsonl").write_text("".join(json.dumps(r) + "\n" for r in receipts) + '{"half')
    (tmp_path / "work" / "state" / "heartbeat.json").write_text(
        json.dumps(
            {
                "phase": "running",
                "launcher_state": "running",
                "push_seq": 4,
                "gpu_mem_used_mib": 61002,
                "gpu_mem_total_mib": 97887,
            }
        )  # fmt: skip
    )

    def check_kernel_rows() -> None:
        kernels = {row["kernel"]: row for row in ns["kernel_rows"](settings)}
        assert set(kernels) == {"k6_rmsnorm_fp32", "k7_residual_add_rmsnorm"}
        active = kernels["k6_rmsnorm_fp32"]
        assert active["activo"] is True and active["paridad"] is True
        assert active["error_max"] == 0.0  # zero error is a value, not "missing"
        assert active["aceleracion"] == 3.2 and active["trabajador"] == "w0"
        fallen = kernels["k7_residual_add_rmsnorm"]
        assert fallen["activo"] is False and fallen["estado"] == "fallback"
        assert fallen["motivo"] == "never launched"

    check_kernel_rows()  # from kernels/<worker>.json
    verdict = ns["kernel_gate_rows"](settings)
    assert verdict == [
        {"trabajador": "w0", "ok": False, "bloqueantes": "k7_residual_add_rmsnorm",
         "política": "measured", "trabajo": "V12_5_CN"}
    ]  # fmt: skip
    (run / "kernels" / "w0.json").unlink()
    check_kernel_rows()  # from status.json["kernel_tables"]
    (run / "status.json").write_text(
        json.dumps({"state": "running", "queue": {"counts": {"done": 2}}})
    )
    check_kernel_rows()  # from the receipts
    (run / "status.json").write_text(
        json.dumps(
            {
                "state": "running",
                "queue": {"counts": {"done": 2, "running": 1}},
                "preflight": [{"name": "session_store_v13", "ok": True, "detail": "7 chunks"}],
            }
        )
    )
    assert ns["preflight_rows"](settings)[0]["comprobación"] == "session_store_v13"
    rows = ns["receipt_rows"](settings)
    assert rows[0]["modelo"] == "V12_5" and rows[0]["épocas"] == 12
    assert rows[0]["sha_checkpoint"] == "abababababab"

    capsys.readouterr()
    assert ns["follow"](once=True, settings=settings) == "running"
    out = capsys.readouterr().out
    assert "fase=running" in out and '"done": 2' in out and "61002/97887" in out
    ns["show_table"](ns["kernel_rows"](settings))
    assert "k6_rmsnorm_fp32" in capsys.readouterr().out


@needs_rclone
def test_a_notebook_runs_end_to_end_against_the_bootstrap_double(
    vmd: VmDouble,
    notebook_mod: Any,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    vmd.set_plan(duration_s=1.5, final_state="campaign_complete")
    vm = vmd.boot("vm_nb", relay_index=1)
    (vm["boot"] / "v13_node.env").unlink()  # the notebook writes the settings itself
    for key, value in vmd.env(vm).items():
        monkeypatch.setenv(key, value)
    for key, value in {
        "V13_CAMPAIGN_ID": "c1", "V13_KERNEL_WAIT_S": "0", "V13_REFRESH_S": "0.5",
        "V13_LAUNCH_SETTLE_S": "0", "V13_CCU_RATE": "13.08", "V13_CCU_BUDGET": "300",
    }.items():  # fmt: skip
        monkeypatch.setenv(key, value)
    namespace: dict[str, Any] = {}
    for index, source in enumerate(notebook_mod.code_cells("f1")):
        exec(compile(source, f"cell{index}", "exec"), namespace)
    out = capsys.readouterr().out
    assert "node f1 is ready" in out and "launching: python" in out
    assert "Fase final: finished" in out
    assert "Resultados confirmados en Drive" in out and "colab stop -s f1" in out
    assert "TRITON_CACHE_DIR=" in out and "MARS_TITAN_EPISODIC_NATIVE=" in out
    env_file = (vm["boot"] / "v13_node.env").read_text()
    assert "V13_NODE=f1\n" in env_file and "V13_CCU_BUDGET=300\n" in env_file
    marker = json.loads((vmd.remote_run() / "_SYNC_OK.json").read_text())
    assert marker["final"] is True and marker["launcher_state"] == "completed"


def test_runbook_documents_the_real_commands() -> None:
    text = RUNBOOK_PATH.read_text(encoding="utf-8")
    for needle in (
        "uv tool install google-colab-cli",
        "rclone config create gdrive drive",
        "colab new -s",
        "--gpu G4",
        "colab usage",
        "colab stop -s",
        "colab_g4_relay_watcher_v13.py run",
        "--dry-run",
        "pack-code",
        "data-manifest",
        "MANIFEST.sha256",
        "22,5",
        "2.000",
    ):
        assert needle in text, needle
    assert "holdout_2024" in text  # the rule is stated, never a path to it
    assert "/home/gpic/.gemini" not in text


# ---------------------------------------------------------------------------
# 6. Contract with the campaign launcher written by another engineer
# ---------------------------------------------------------------------------

LAUNCHER_PATH = REPO_ROOT / "scripts" / "run_family_campaign_v13_fp32.py"
LAUNCHER_MODULE = REPO_ROOT / "src" / "mars_titan" / "training" / "campaign_v13" / "launcher.py"
needs_launcher = pytest.mark.skipif(
    not (LAUNCHER_PATH.is_file() and LAUNCHER_MODULE.is_file()),
    reason="the v13 campaign launcher is not in this tree yet",
)


@needs_launcher
def test_the_real_launcher_accepts_every_flag_the_bootstrap_passes() -> None:
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="2")
    env["PYTHONPATH"] = os.pathsep.join([str(REPO_ROOT / "src"), str(REPO_ROOT / "scripts")])
    out = subprocess.run(
        [sys.executable, str(LAUNCHER_PATH), "--help"],
        capture_output=True,
        text=True,
        env=env,
        cwd=REPO_ROOT,
        timeout=600,
        check=False,
    )
    assert out.returncode == 0, out.stderr[-2000:]
    bootstrap = BOOTSTRAP_PATH.read_text()
    for flag in ("--node", "--hardware", "--data-root", "--out-root", "--campaign-id",
                 "--relay-hours", "--workers", "--ccu-rate", "--ccu-budget"):  # fmt: skip
        assert flag in out.stdout, flag
        assert flag in bootstrap, flag
    for choice in ("f1", "f2", "f3", "f4", "f5", "rtx_pro_6000"):
        assert choice in out.stdout, choice


@needs_launcher
def test_every_final_state_of_the_real_launcher_is_understood(tmp_path: Path) -> None:
    import re

    tools = _load(_tools(tmp_path), "v13_bootstrap_tools")
    source = LAUNCHER_MODULE.read_text(encoding="utf-8")
    states = set(re.findall(r'\bstate\s*=\s*"([a-z_]+)"', source))
    states |= set(re.findall(r'publish\("([a-z_]+)"\)', source))
    # The end-of-run state is decided in final_state(): every string it can return counts.
    body = source[source.index("def final_state(") :]
    body = body[: body.index("\ndef ", 1)]
    states |= {a or b for a, b in re.findall(r'return "([a-z_]+)"|else "([a-z_]+)"', body)}
    assert {
        "campaign_complete",
        "all_jobs_failed",
        "relay_complete",
        "workers_failed",
        "stopped_with_open_jobs",
    } <= states
    assert tools.LAUNCHER_STATE_ALIASES["all_jobs_failed"] == "failed"
    unknown = sorted(states - set(tools.LAUNCHER_STATE_ALIASES))
    assert unknown == [], f"launcher states the bootstrap does not understand: {unknown}"
    assert tools.LAUNCHER_STATE_ALIASES["relay_complete"] == "relay_timeout"
    assert tools.LAUNCHER_STATE_ALIASES["campaign_complete"] == "completed"
    # The launcher keeps its own stop flag in the run directory; it must never be pushed.
    package = "".join(p.read_text(encoding="utf-8") for p in LAUNCHER_MODULE.parent.glob("*.py"))
    assert 'node_dir / "STOP"' in package and "STOP" in tools.NEVER_PUSH_PATHS


# ---------------------------------------------------------------------------
# 4b. The same bootstrap with the dataset published as bundles (tar + zstd)
# ---------------------------------------------------------------------------

PACKER_PATH = REPO_ROOT / "scripts" / "pack_dataset_bundles_v13.py"
needs_zstd = pytest.mark.skipif(shutil.which("zstd") is None, reason="needs the zstd binary")


@pytest.fixture(scope="module")
def pack_mod() -> Any:
    return _load(PACKER_PATH, "pack_dataset_bundles_v13")


def _publish_bundles(vmd: VmDouble, pack_mod: Any, target_bytes: int = 1500) -> dict[str, Any]:
    """What the operator does on the DGX: manifest, bundles, and only those go to Drive."""
    target = vmd.remote_root / "data" / "dataset_v13_launch"
    if target.exists():
        shutil.rmtree(target)
    staging = vmd.tmp / "staging_bundles"
    if staging.exists():
        shutil.rmtree(staging)
    manifest = staging / "MANIFEST.sha256"
    vmd.mod.build_data_manifest(vmd.data_src, manifest)
    index = pack_mod.pack(
        vmd.data_src, manifest, staging / "out", target_bytes=target_bytes, jobs=2, threads=1
    )
    assert pack_mod.verify(manifest, staging / "out", jobs=2) == []
    (target / "bundles").mkdir(parents=True)
    for entry in index["shards"]:
        shutil.copy(staging / "out" / "bundles" / entry["name"], target / "bundles")
    shutil.copy(manifest, target / "MANIFEST.sha256")
    shutil.copy(staging / "out" / "BUNDLES.json", target / "BUNDLES.json")
    return index


def _boot_log(vm: dict[str, Path]) -> str:
    return (vm["work"] / "logs" / "bootstrap.log").read_text()


@needs_rclone
@needs_zstd
def test_bootstrap_takes_the_dataset_from_bundles_and_hashes_every_file(
    vmd: VmDouble, pack_mod: Any
) -> None:
    index = _publish_bundles(vmd, pack_mod)
    assert len(index["shards"]) >= 3
    vm = vmd.boot("vm", relay_index=1)
    out = vmd.run(vm, "prepare")
    assert out.returncode == 0, out.stdout + out.stderr
    data = vm["work"] / "data" / "dataset_v13_launch"
    sources = sorted(p for p in vmd.data_src.rglob("*") if p.is_file())
    assert len(sources) == index["n_files"]
    for path in sources:
        assert (data / path.relative_to(vmd.data_src)).read_bytes() == path.read_bytes()
    assert sorted(p.name for p in data.iterdir()) == ["blocks", "store"]  # no bundle left behind
    report = json.loads((vm["work"] / "state" / "data_verify.json").read_text())
    assert report["ok"] is True and report["files"] == index["n_files"]
    assert report["covered_by_dataset_manifests"] == 4
    assert list((vm["work"] / "cache" / "bundles").iterdir()) == []  # removed once unpacked
    log = _boot_log(vm)
    assert "data plan (bundles)" in log
    assert f"unpacked {len(index['shards'])} bundles" in log
    # Fail fast: the environment is built before the (longer) data download.
    assert log.index("building the locked environment") < log.index("data plan (bundles)")
    # Idempotent: a second pass downloads and unpacks nothing.
    out = vmd.run(vm, "prepare")
    assert out.returncode == 0, out.stdout + out.stderr
    log = _boot_log(vm)
    assert "data already verified (bundles" in log and log.count("data plan (bundles)") == 1


@needs_rclone
@needs_zstd
def test_bootstrap_rejects_a_damaged_bundle_and_recovers_once_it_is_repaired(
    vmd: VmDouble, pack_mod: Any
) -> None:
    index = _publish_bundles(vmd, pack_mod)
    remote = vmd.remote_root / "data" / "dataset_v13_launch"
    victim = remote / "bundles" / index["shards"][0]["name"]
    good = victim.read_bytes()
    victim.write_bytes(good[:-3] + bytes(b ^ 0xFF for b in good[-3:]))
    vm = vmd.boot("vm", relay_index=1)
    out = vmd.run(vm, "prepare", V13_DATA_STEP_RETRIES="1")
    assert out.returncode == 3
    hb = vmd.heartbeat(vm)
    assert hb["phase"] == "failed" and hb["step"] == "data"
    assert "bundle extraction failed" in hb["error"] and "differs from BUNDLES.json" in hb["error"]
    state = vm["work"] / "state"
    assert not (state / "done.data").exists()
    assert not (vm["work"] / "cache" / "bundles" / victim.name).exists()  # fetched again next time
    done = sorted(p.name for p in (state / "bundles_done").glob("*.done"))
    assert len(done) == len(index["shards"]) - 1 and victim.name + ".done" not in done
    # The operator repairs the bundle; the same VM only fetches what is still pending.
    victim.write_bytes(good)
    (vm["boot"] / "v13_rclone.conf").write_text(vmd.conf_text)
    out = vmd.run(vm, "prepare", V13_DATA_STEP_RETRIES="1")
    assert out.returncode == 0, out.stdout + out.stderr
    assert '"pending_bundles": 1' in _boot_log(vm)
    report = json.loads((state / "data_verify.json").read_text())
    assert report["ok"] is True and report["files"] == index["n_files"]


@needs_rclone
@needs_zstd
def test_bootstrap_refuses_bundles_built_for_another_manifest(vmd: VmDouble, pack_mod: Any) -> None:
    _publish_bundles(vmd, pack_mod)
    listing = vmd.remote_root / "data" / "dataset_v13_launch" / "MANIFEST.sha256"
    lines = listing.read_text().splitlines()
    listing.write_text("\n".join(lines[:-1]) + "\n")  # a manifest that lost one file
    vm = vmd.boot("vm", relay_index=1)
    out = vmd.run(vm, "prepare", V13_DATA_STEP_RETRIES="1")
    assert out.returncode == 3
    hb = vmd.heartbeat(vm)
    assert hb["step"] == "data" and "different MANIFEST.sha256" in hb["error"]
    assert not (vm["work"] / "data" / "dataset_v13_launch" / "store").exists()


@needs_rclone
@needs_zstd
def test_bootstrap_can_fetch_only_some_groups_of_the_dataset(vmd: VmDouble, pack_mod: Any) -> None:
    _publish_bundles(vmd, pack_mod)
    vm = vmd.boot("vm", relay_index=1, V13_DATA_GROUPS="store/CN")
    out = vmd.run(vm, "prepare")
    assert out.returncode == 0, out.stdout + out.stderr
    data = vm["work"] / "data" / "dataset_v13_launch"
    assert (data / "store" / "CN" / "modern" / "chunk_00000" / "prices.npy").is_file()
    assert not (data / "blocks").exists()
    report = json.loads((vm["work"] / "state" / "data_verify.json").read_text())
    assert report["ok"] is True and report["files"] == 3  # store manifest + two arrays
    # A group that does not exist is an error, not an empty dataset.
    vm = vmd.boot("vm_b", relay_index=1, V13_DATA_GROUPS="store/JP")
    out = vmd.run(vm, "prepare", V13_DATA_STEP_RETRIES="1")
    assert out.returncode == 3
    assert "not in BUNDLES.json: store/JP" in vmd.heartbeat(vm)["error"]


@needs_rclone
def test_bootstrap_groups_need_the_bundle_layout(vmd: VmDouble) -> None:
    vm = vmd.boot("vm", relay_index=1, V13_DATA_GROUPS="store/CN")  # file-by-file layout on Drive
    out = vmd.run(vm, "prepare", V13_DATA_STEP_RETRIES="1")
    assert out.returncode == 3
    hb = vmd.heartbeat(vm)
    assert hb["step"] == "data" and "needs the bundle layout" in hb["error"]


@needs_rclone
@needs_zstd
@pytest.mark.skipif(
    subprocess.run(
        ["python3", "-c", "import zstandard"], capture_output=True, check=False
    ).returncode
    != 0,
    reason="the system python3 has no zstandard module",
)
def test_bootstrap_unpacks_bundles_with_the_python_module_when_there_is_no_zstd_binary(
    vmd: VmDouble, pack_mod: Any
) -> None:
    index = _publish_bundles(vmd, pack_mod)
    vm = vmd.boot("vm", relay_index=1)
    out = vmd.run(vm, "prepare", V13_ZSTD_MODE="python")
    assert out.returncode == 0, out.stdout + out.stderr
    report = json.loads((vm["work"] / "state" / "data_verify.json").read_text())
    assert report["ok"] is True and report["files"] == index["n_files"]


@needs_rclone
@needs_zstd
def test_bootstrap_uses_bundles_already_pushed_to_the_cache(vmd: VmDouble, pack_mod: Any) -> None:
    """When Drive throttles, the operator can push the bundles straight into the VM cache."""
    index = _publish_bundles(vmd, pack_mod)
    remote_bundles = vmd.remote_root / "data" / "dataset_v13_launch" / "bundles"
    vm = vmd.boot("vm", relay_index=1)
    cache = vm["work"] / "cache" / "bundles"
    cache.mkdir(parents=True)
    for entry in index["shards"]:
        shutil.move(str(remote_bundles / entry["name"]), cache / entry["name"])
    assert list(remote_bundles.iterdir()) == []  # Drive only has the manifest and the index
    out = vmd.run(vm, "prepare", V13_DATA_STEP_RETRIES="1")
    assert out.returncode == 0, out.stdout + out.stderr
    assert f'"cached_bundles": {len(index["shards"])}' in _boot_log(vm)
    assert '"download_bytes": 0' in _boot_log(vm)
    report = json.loads((vm["work"] / "state" / "data_verify.json").read_text())
    assert report["ok"] is True and report["files"] == index["n_files"]
    # A pushed bundle with the right size and the wrong content is still refused.
    index = _publish_bundles(vmd, pack_mod)
    vm = vmd.boot("vm_b", relay_index=1)
    cache = vm["work"] / "cache" / "bundles"
    cache.mkdir(parents=True)
    name = index["shards"][0]["name"]
    blob = (remote_bundles / name).read_bytes()
    (cache / name).write_bytes(blob[:-2] + bytes(b ^ 0xFF for b in blob[-2:]))
    (remote_bundles / name).unlink()
    out = vmd.run(vm, "prepare", V13_DATA_STEP_RETRIES="1")
    assert out.returncode == 3
    assert "differs from BUNDLES.json" in vmd.heartbeat(vm)["error"]


# ---------------------------------------------------------------------------
# 7. Multi-GPU G4 -> H100 priority fallback, strict rejection, mixed ledger & sm_90 bootstrap
# ---------------------------------------------------------------------------


def test_blackwell_fp32_profile_registers_h100_80gb_sm90_strict_fp32() -> None:
    from mars_titan.ops.blackwell_fp32_profile import (
        HARDWARE_SPECS,
        VALID_HARDWARE_TARGETS,
        WideModelActivationAndVRAMController,
        build_blackwell_profile,
        detect_hardware_target,
        render_launcher_env_and_plan,
    )

    assert "sm_90" in VALID_HARDWARE_TARGETS
    spec = HARDWARE_SPECS["sm_90"]
    assert spec.arch == "sm_90"
    assert spec.vram_gb == pytest.approx(80.0)
    assert spec.usable_vram_gb == pytest.approx(72.0)
    assert spec.bandwidth_gbs == pytest.approx(3350.0)
    assert spec.ccu_per_hour == pytest.approx(18.05)

    prof = build_blackwell_profile("h100_80gb", precision="fp32_strict")
    assert prof.target == "sm_90"
    assert prof.precision == "fp32_strict"
    assert prof.allow_tf32 is False
    assert prof.autocast_enabled is False
    assert prof.matmul_precision == "highest"
    assert prof.cuda_arch_list == "9.0"
    assert prof.detected_compute_capability == (9, 0)
    assert prof.detected_vram_gb == pytest.approx(80.0)
    assert prof.mps_enabled is True
    assert prof.use_pinned_prefetch is True
    env = prof.env_dict()
    assert env["TORCH_CUDA_ARCH_LIST"] == "9.0"
    assert env["CMAKE_CUDA_ARCHITECTURES"] == "90"
    assert env["NVIDIA_TF32_OVERRIDE"] == "0"
    assert env["CUDA_DEVICE_MAX_CONNECTIONS"] == "8"
    assert "CUDA_MPS_PIPE_DIRECTORY" in env

    det_target, det_info = detect_hardware_target(
        device_name="NVIDIA H100 80GB HBM3", compute_capability=(9, 0), vram_gb=80.0
    )
    assert det_target == "sm_90"
    assert det_info["compute_capability"] == (9, 0)
    assert det_info["is_native_blackwell"] is False

    plan = render_launcher_env_and_plan("h100_80gb", precision="fp32_strict", workers=3)
    assert plan["target"] == "sm_90"
    assert plan["mps_start_cmd"] is not None

    ctrl = WideModelActivationAndVRAMController("h100_80gb")
    assert ctrl.target == "sm_90"
    assert ctrl.spec.usable_vram_gb == pytest.approx(72.0)
    assert ctrl.min_headroom_gb == pytest.approx(8.0)


def test_g4_to_h100_fallback_walks_priority_with_strict_slow_global_pacing(
    harness: Harness, watcher_mod: Any
) -> None:
    # G4 hits 503 on both f1 and f5 on relay 1 -> walks cleanly to H100 at >= 300s global spacing
    # (zero burst), auto-scales workers (f1=3, f5=6) and passes --hardware h100_80gb.
    # On relay 2 of f1, G4 recovers and f1 returns to primary G4 (rtx_pro_6000, workers=4).
    harness.scenario(
        {
            "nodes": {
                "f1": {
                    "refuse_gpus": {"G4": 1},
                    "incarnations": [
                        {"prepare_s": 300, "outcome": "relay_timeout", "run_s": 1800},
                        {"prepare_s": 300, "outcome": "completed", "run_s": 1800},
                    ],
                },
                "f5": {
                    "refuse_gpus": {"G4": 1},
                    "incarnations": [
                        {"prepare_s": 300, "outcome": "completed", "run_s": 1800},
                    ],
                },
            }
        }
    )
    watcher = harness.watcher(
        nodes=["f1", "f5"],
        ccu_rate=11.20,
        gpu_priority=["G4", "H100"],
        poll_seconds=120.0,
        new_retry_seconds=300.0,
    )
    assert watcher.backend._env["COLAB_CLI_ASSIGN_RETRIES"] == "0"
    assert watcher.run() == 0

    new_calls = [
        json.loads(line)
        for line in (harness.root / "calls.jsonl").read_text().splitlines()
        if json.loads(line)["argv"][0] == "new"
    ]
    seq = [(c["argv"][2], c["argv"][4]) for c in new_calls]
    assert seq == [
        ("f1", "G4"),
        ("f5", "G4"),
        ("f1", "H100"),
        ("f5", "H100"),
        ("f1", "G4"),
    ]
    gaps = [b["t"] - a["t"] for a, b in zip(new_calls, new_calls[1:], strict=False)]
    assert all(gap >= 300.0 for gap in gaps), gaps

    f1_r1 = harness.uploaded("f1", 1, "/content/v13_node.env").read_text()
    assert "V13_HARDWARE=h100_80gb\n" in f1_r1
    assert "V13_GPU_TYPE=H100\n" in f1_r1
    assert "V13_ALLOWED_GPUS=G4,H100\n" in f1_r1
    assert "V13_WORKERS=3\n" in f1_r1
    assert "V13_CCU_RATE=18.05\n" in f1_r1

    f5_r1 = harness.uploaded("f5", 1, "/content/v13_node.env").read_text()
    assert "V13_HARDWARE=h100_80gb\n" in f5_r1
    assert "V13_GPU_TYPE=H100\n" in f5_r1
    assert "V13_WORKERS=6\n" in f5_r1
    assert "V13_CCU_RATE=18.05\n" in f5_r1

    f1_r2 = harness.uploaded("f1", 2, "/content/v13_node.env").read_text()
    assert "V13_HARDWARE=rtx_pro_6000\n" in f1_r2
    assert "V13_GPU_TYPE=G4\n" in f1_r2
    assert "V13_WORKERS=4\n" in f1_r2
    assert "V13_CCU_RATE=11.2\n" in f1_r2

    # Custom --h100-workers parser & config override (both scalar and per-node)
    assert watcher_mod._parse_h100_workers("2") == 2
    assert watcher_mod._parse_h100_workers("f1=2,f5=5") == {"f1": 2, "f5": 5}
    cfg_custom = harness.config(
        nodes=["f1", "f5"],
        ccu_rate=11.20,
        gpu_priority=["G4", "H100"],
        h100_workers={"f1": 2, "f5": 5},
        node_env={"f5": {"V13_WORKERS": "8"}},
    )
    assert cfg_custom.workers_for("f1", "G4") == 4
    assert cfg_custom.workers_for("f5", "G4") == 8
    assert cfg_custom.workers_for("f1", "H100") == 2
    assert cfg_custom.workers_for("f5", "H100") == 5


def test_disallowed_gpus_a100_l4_t4_cpu_rejected_with_zero_creds_and_zero_failure_burn(
    harness: Harness,
) -> None:
    # Config validation strictly forbids A100/L4/T4/CPU across all GPU selection flags.
    for bad in (
        {"gpu": "A100"},
        {"gpu": "L4"},
        {"gpu": "T4"},
        {"gpu": "CPU"},
        {"gpu_priority": ["G4", "A100"]},
        {"gpu_priority": ["G4", "L4"]},
        {"gpu_priority": ["G4", "T4"]},
        {"gpu_priority": ["G4", "CPU"]},
        {"node_gpu_priority": {"f1": ["A100"]}},
    ):
        with pytest.raises(ValueError):
            harness.config(**bad).validate()

    # Runtime server-side hardware gate: pre-existing A100 + downgraded L4, T4, CPU -> all stopped
    # immediately with 0 credentials uploaded, 0 failure burn, then genuine H100 accepted.
    subprocess.run([str(harness.colab), "new", "-s", "f1", "--gpu", "A100"], check=True)
    harness.scenario(
        {
            "nodes": {
                "f1": {
                    "server_hardware": ["A100", "L4", "T4", "CPU", "H100"],
                    "incarnations": [
                        {"prepare_s": 300, "outcome": "completed", "run_s": 600},
                    ]
                    * 5,
                }
            }
        }
    )
    watcher = harness.watcher(
        nodes=["f1"],
        ccu_rate=11.20,
        gpu_priority=["G4", "H100"],
        poll_seconds=120.0,
        new_retry_seconds=300.0,
        max_failures=1,
    )
    assert watcher.run() == 0
    node = watcher.state["nodes"]["f1"]
    assert node["phase"] == "completed"
    assert node["failures"] == 0
    assert len(node["sessions"]) == 1
    assert node["sessions"][0]["gpu_type"] == "H100"
    assert node["sessions"][0]["ccu_rate"] == pytest.approx(18.05)

    for bad_inc in (1, 2, 3, 4):
        assert not harness.uploaded("f1", bad_inc, "/content/v13_rclone.conf").exists()
        assert not harness.uploaded("f1", bad_inc, "/content/colab_g4_bootstrap_v13.sh").exists()
    assert harness.uploaded("f1", 5, "/content/v13_rclone.conf").exists()
    assert len(harness.calls("stop")) == 5

    events = [
        json.loads(line) for line in (harness.state_dir / "events.jsonl").read_text().splitlines()
    ]
    wrong = [e for e in events if e.get("event") == "wrong_hardware"]
    assert [e["got"] for e in wrong] == ["A100", "L4", "T4", "CPU"]


def test_mixed_g4_and_h100_ccu_ledger_accounting_and_live_usage_refinement(
    harness: Harness, watcher_mod: Any, tmp_path: Path
) -> None:
    # 1. Pure ledger verification: 10h G4 (11.20) + 5h H100 (18.05) = 202.25 CCU exact.
    ledger = watcher_mod.CcuLedger(
        rate=11.20, cap=2000.0, reserve=40.0, budgets={"f1": 980.0, "f5": 980.0}
    )
    ledger.open("f1", 0.0, gpu_type="G4", ccu_rate=11.20)
    ledger.close("f1", 10.0 * 3600.0, "relay_timeout")
    ledger.open("f1", 10.0 * 3600.0, gpu_type="H100", ccu_rate=18.05)
    ledger.close("f1", 15.0 * 3600.0, "completed")
    assert ledger.spent_node("f1", 20.0 * 3600.0) == pytest.approx(10.0 * 11.20 + 5.0 * 18.05)
    ledger.open("f5", 15.0 * 3600.0, gpu_type="H100", ccu_rate=18.05)
    assert ledger.active_rate("f5") == pytest.approx(18.05)
    assert ledger.active_rate_total() == pytest.approx(18.05)
    # Hard cap check at 2,000 CCU (usable 1,960): H100 hours remaining reflects 18.05/h rate.
    expected_f5_h = (980.0) / 18.05
    assert ledger.hours_affordable("f5", 15.0 * 3600.0, rate=18.05) == pytest.approx(expected_f5_h)
    assert ledger.hours_affordable("f5", 15.0 * 3600.0, rate=11.20) == pytest.approx(980.0 / 11.20)

    # 2. Full E2E mixed G4 + H100 run enforcing hard cap strictly <= cap - reserve.
    harness.scenario(
        {
            "usage": {
                "balance": 2500.0,
                "rate_by_gpu": {"G4": 11.20, "H100": 18.05},
            },
            "nodes": {
                "f1": {
                    "incarnations": [
                        {"prepare_s": 300, "outcome": "overrun", "stop_delay_s": 120},
                    ]
                },
                "f5": {
                    "refuse_gpus": {"G4": 99},
                    "incarnations": [
                        {"prepare_s": 300, "outcome": "overrun", "stop_delay_s": 120},
                    ],
                },
            },
        }
    )
    watcher = harness.watcher(
        nodes=["f1", "f5"],
        ccu_rate=11.20,
        ccu_cap=200.0,
        ccu_reserve=20.0,
        gpu_priority=["G4", "H100"],
        poll_seconds=120.0,
        new_retry_seconds=300.0,
    )
    assert watcher.run() == harness.mod.EXIT_CODES["budget_exhausted"]
    s_f1 = watcher.state["nodes"]["f1"]["sessions"][0]
    s_f5 = watcher.state["nodes"]["f5"]["sessions"][0]
    assert s_f1["gpu_type"] == "G4" and s_f1["ccu_rate"] == pytest.approx(11.20)
    assert s_f5["gpu_type"] == "H100" and s_f5["ccu_rate"] == pytest.approx(18.05)
    expected_f1 = (s_f1["closed_epoch"] - s_f1["created_epoch"]) / 3600.0 * 11.20
    expected_f5 = (s_f5["closed_epoch"] - s_f5["created_epoch"]) / 3600.0 * 18.05
    total = watcher.ledger.spent_total(harness.clock.now)
    assert total == pytest.approx(expected_f1 + expected_f5)
    assert total <= 180.0 + 1e-6  # never above cap - reserve
    assert total > 140.0
    # Combined rate 29.25/h matches G4 (11.20) + H100 (18.05) -> no spurious mismatch alert!
    events = [
        json.loads(line) for line in (harness.state_dir / "events.jsonl").read_text().splitlines()
    ]
    assert not any(e["event"] == "ccu_rate_mismatch" for e in events)

    # 3. Optional live 'colab usage' hourly rate refinement on H100 (18.05 est -> 19.40 live).
    live_root = tmp_path / "live_refine"
    live_root.mkdir()
    h2 = Harness(live_root, watcher_mod)
    h2.scenario(
        {
            "usage": {"balance": 2000.0, "rate_by_gpu": {"H100": 19.40}},
            "nodes": {
                "f1": {
                    "refuse_gpus": {"G4": 99},
                    "incarnations": [{"prepare_s": 300, "outcome": "completed", "run_s": 3600}],
                }
            },
        }
    )
    w2 = h2.watcher(
        nodes=["f1"],
        ccu_rate=11.20,
        gpu_priority=["G4", "H100"],
        refine_ccu_rate_from_usage=True,
        poll_seconds=120.0,
        new_retry_seconds=300.0,
    )
    assert w2.run() == 0
    rec = w2.state["nodes"]["f1"]["sessions"][0]
    assert rec["gpu_type"] == "H100"
    assert rec["ccu_rate"] == pytest.approx(19.40)
    assert rec["ccu_rate_source"] == "colab_usage"
    assert w2.state["live_gpu_ccu_rates"]["H100"] == pytest.approx(19.40)
    env_text = h2.uploaded("f1", 1, "/content/v13_node.env").read_text()
    assert "V13_CCU_RATE=19.4\n" in env_text
    hours = (rec["closed_epoch"] - rec["created_epoch"]) / 3600.0
    assert w2.ledger.spent_node("f1", h2.clock.now) == pytest.approx(hours * 19.40)


def test_4b_ladder_node_is_strictly_locked_to_g4_only(harness: Harness) -> None:
    # Explicit H100 override on an XL_4B / scale-ladder node is forbidden at validation time.
    with pytest.raises(ValueError, match="G4-only"):
        harness.config(
            nodes=["f3"],
            ccu_rate=11.20,
            node_gpu_priority={"f3": ["G4", "H100"]},
            node_env={
                "f3": {
                    "V13_LAUNCHER_EXTRA_ARGS": (
                        "--only V12_5_SCALE_LADDER__CN__moderno__s42 --ladder-sizes S_17M,XL_4B"
                    )
                }
            },
        ).validate()

    # Global G4,H100 with f1 allowed H100 fallback + f3 locked to G4 (both explicit
    # node_gpu_priority and automatic XL_4B guard): f3 NEVER requests H100 and rejects any H100.
    subprocess.run([str(harness.colab), "new", "-s", "f3", "--gpu", "H100"], check=True)
    harness.scenario(
        {
            "nodes": {
                "f1": {
                    "refuse_gpus": {"G4": 1},
                    "incarnations": [{"prepare_s": 300, "outcome": "completed", "run_s": 600}],
                },
                "f3": {
                    "refuse_gpus": {"G4": 1},
                    "server_hardware": ["H100", "G4"],
                    "incarnations": [
                        {"prepare_s": 300, "outcome": "completed", "run_s": 600},
                        {"prepare_s": 300, "outcome": "completed", "run_s": 600},
                    ],
                },
            }
        }
    )
    watcher = harness.watcher(
        nodes=["f1", "f3"],
        ccu_rate=11.20,
        gpu_priority=["G4", "H100"],
        node_gpu_priority={"f3": ["G4"]},
        node_env={
            "f3": {
                "V13_LAUNCHER_EXTRA_ARGS": (
                    "--only V12_5_SCALE_LADDER__CN__moderno__s42 --ladder-sizes XL_4B"
                )
            }
        },
        poll_seconds=120.0,
        new_retry_seconds=300.0,
        max_failures=1,
    )
    assert watcher.cfg.gpu_priority_for("f1") == ["G4", "H100"]
    assert watcher.cfg.gpu_priority_for("f3") == ["G4"]
    assert watcher.run() == 0

    # Even without explicit node_gpu_priority, XL_4B ladder node auto-locks to ["G4"].
    auto_cfg = harness.config(
        nodes=["f1", "f3"],
        ccu_rate=11.20,
        gpu_priority=["G4", "H100"],
        node_env={
            "f3": {
                "V13_LAUNCHER_EXTRA_ARGS": (
                    "--only V12_5_SCALE_LADDER__CN__moderno__s42 --ladder-sizes XL_4B"
                )
            }
        },
    )
    auto_cfg.validate()
    assert auto_cfg.gpu_priority_for("f3") == ["G4"]
    # Meanwhile a node with --skip V12_5_SCALE_LADDER still gets H100 fallback.
    skip_cfg = harness.config(
        nodes=["f3"],
        ccu_rate=11.20,
        gpu_priority=["G4", "H100"],
        node_env={"f3": {"V13_LAUNCHER_EXTRA_ARGS": "--blocks quant40 --skip V12_5_SCALE_LADDER"}},
    )
    skip_cfg.validate()
    assert skip_cfg.gpu_priority_for("f3") == ["G4", "H100"]

    # Every 'colab new' issued by the watcher for f3 requested G4 (never H100).
    watcher_f3_news = [c for c in harness.calls("new")[1:] if c[2] == "f3"]
    assert watcher_f3_news and all(c[4] == "G4" for c in watcher_f3_news)
    # Pre-existing H100 on f3 (incarnation 1) received 0 credentials and was stopped immediately.
    assert not harness.uploaded("f3", 1, "/content/v13_rclone.conf").exists()
    assert watcher.state["nodes"]["f3"]["failures"] == 0
    assert watcher.state["nodes"]["f3"]["sessions"][0]["gpu_type"] == "G4"
    assert watcher.state["nodes"]["f1"]["sessions"][0]["gpu_type"] == "H100"
    f3_env = harness.uploaded("f3", 2, "/content/v13_node.env").read_text()
    assert "V13_HARDWARE=rtx_pro_6000\n" in f3_env
    assert "V13_ALLOWED_GPUS=G4\n" in f3_env


@needs_rclone
def test_bootstrap_h100_sm90_detection_kernel_cache_and_auto_scaled_workers(
    vmd: VmDouble, monkeypatch: pytest.MonkeyPatch
) -> None:
    for var in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        monkeypatch.delenv(var, raising=False)
    fake_nproc = vmd.bin / "nproc"
    fake_nproc.write_text('#!/usr/bin/env bash\necho "${FAKE_NPROC:-26}"\n', encoding="utf-8")
    fake_nproc.chmod(0o755)

    h100_gpu = {
        "FAKE_GPU_NAME": "NVIDIA H100 80GB HBM3",
        "FAKE_GPU_CAP": "9.0",
        "FAKE_GPU_MEM_MIB": "81559",
    }

    # --- H100 relay 1 on f1: compiles sm_90 native + Triton, caches to Drive, workers=3 ---
    vmd.set_plan(duration_s=1.5, final_state="relay_timeout")
    vm1 = vmd.boot(
        "vm_h100_r1",
        relay_index=1,
        V13_NODE="f1",
        V13_ALLOWED_GPUS="G4,H100",
        V13_CCU_RATE="18.05",
    )
    out1 = vmd.run(vm1, FAKE_NPROC="26", **h100_gpu)
    assert out1.returncode == 0, out1.stdout[-3000:] + out1.stderr[-2000:]

    hw1 = json.loads((vm1["work"] / "state" / "hardware.json").read_text())
    assert hw1["gpu_type"] == "H100"
    assert hw1["hardware"] == "h100_80gb"
    assert hw1["sm_arch"] == "sm_90"
    assert hw1["gpu_memory_gib"] == 79

    verify_calls = vmd.calls("verify_env")
    assert (
        verify_calls and "--gpu-pattern H100 --capability 9.0 --min-vram-gib 76" in verify_calls[0]
    )

    rec1 = json.loads((vm1["work"] / "runs" / "c1" / "f1" / "launch_record_1.json").read_text())
    argv1 = rec1["argv"]
    assert argv1[argv1.index("--hardware") + 1] == "h100_80gb"
    assert argv1[argv1.index("--workers") + 1] == "3"  # auto-scaled H100 f1=3
    env1 = rec1["env"]
    assert env1["TORCH_CUDA_ARCH_LIST"] == "9.0"
    assert env1["CMAKE_CUDA_ARCHITECTURES"] == "90"
    assert env1["NVIDIA_TF32_OVERRIDE"] == "0"
    # 26 vCPU / 3 workers = 8 -> clamped to upper bound 6
    for var in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        assert env1[var] == "6", f"{var}={env1[var]!r}"

    configure = next(c for c in vmd.calls("cmake") if c.startswith("-S"))
    assert "-DCMAKE_CUDA_ARCHITECTURES=90" in configure
    assert len(list((vmd.remote_root / "kernels" / "native").glob("sm_90-*.tar.gz"))) == 1
    assert len(list((vmd.remote_root / "kernels" / "triton").glob("sm_90-*-f1.tar.gz"))) == 1
    assert not (vm1["work"] / "secrets" / "rclone.conf").exists()
    assert not (vm1["boot"] / "v13_rclone.conf").exists()

    # --- H100 relay 2 on a brand new VM: restores sm_90 native + Triton caches with 0 rebuild ---
    cmake_calls_before = len(vmd.calls("cmake"))
    vmd.set_plan(duration_s=0.8, final_state="campaign_complete")
    vm2 = vmd.boot(
        "vm_h100_r2",
        relay_index=2,
        V13_NODE="f1",
        V13_ALLOWED_GPUS="G4,H100",
        V13_GPU_TYPE="H100",
        V13_HARDWARE="h100_80gb",
        V13_CCU_RATE="18.05",
    )
    out2 = vmd.run(vm2, FAKE_NPROC="26", **h100_gpu)
    assert out2.returncode == 0, out2.stdout[-3000:] + out2.stderr[-2000:]
    rec2 = json.loads((vm2["work"] / "runs" / "c1" / "f1" / "launch_record_2.json").read_text())
    assert rec2["resumed_sessions"] == 1
    assert rec2["triton_cache_before"] == ["kernel_1.cubin"]
    assert rec2["native_exists"] is True
    assert len(vmd.calls("cmake")) == cmake_calls_before

    # --- H100 f5 auto-scales to 6 workers (26 vCPU / 6 = 4 threads/worker) ---
    vmd.set_plan(duration_s=0.5, final_state="campaign_complete")
    vm_f5 = vmd.boot(
        "vm_h100_f5",
        relay_index=1,
        V13_NODE="f5",
        V13_ALLOWED_GPUS="G4,H100",
        V13_CCU_RATE="18.05",
    )
    out_f5 = vmd.run(vm_f5, FAKE_NPROC="26", **h100_gpu)
    assert out_f5.returncode == 0, out_f5.stdout[-3000:] + out_f5.stderr[-2000:]
    rec_f5 = json.loads((vm_f5["work"] / "runs" / "c1" / "f5" / "launch_record_1.json").read_text())
    assert rec_f5["argv"][rec_f5["argv"].index("--hardware") + 1] == "h100_80gb"
    assert rec_f5["argv"][rec_f5["argv"].index("--workers") + 1] == "6"
    assert rec_f5["env"]["OMP_NUM_THREADS"] == "4"


@needs_rclone
@pytest.mark.parametrize(
    ("env_lines", "gpu_overrides", "needle"),
    [
        # H100 < 76 GiB strictly rejected
        (
            {"V13_ALLOWED_GPUS": "G4,H100"},
            {
                "FAKE_GPU_NAME": "NVIDIA H100 80GB HBM3",
                "FAKE_GPU_CAP": "9.0",
                "FAKE_GPU_MEM_MIB": "76800",  # 75 GiB < 76 GiB
            },
            "76",
        ),
        # G4 < 88 GiB strictly rejected
        (
            {"V13_ALLOWED_GPUS": "G4,H100"},
            {
                "FAKE_GPU_NAME": "NVIDIA RTX PRO 6000 Blackwell Server Edition",
                "FAKE_GPU_CAP": "12.0",
                "FAKE_GPU_MEM_MIB": "89088",  # 87 GiB < 88 GiB
            },
            "88",
        ),
        # A100 80GB / 40GB / L4 / T4 strictly rejected even when G4,H100 allowed
        (
            {"V13_ALLOWED_GPUS": "G4,H100"},
            {
                "FAKE_GPU_NAME": "NVIDIA A100-SXM4-80GB",
                "FAKE_GPU_CAP": "8.0",
                "FAKE_GPU_MEM_MIB": "81920",
            },
            "A100-SXM4-80GB",
        ),
        (
            {"V13_ALLOWED_GPUS": "G4,H100"},
            {
                "FAKE_GPU_NAME": "NVIDIA L4",
                "FAKE_GPU_CAP": "8.9",
                "FAKE_GPU_MEM_MIB": "23034",
            },
            "NVIDIA L4",
        ),
        # H100 rejected on G4-only (4B ladder) node
        (
            {"V13_ALLOWED_GPUS": "G4"},
            {
                "FAKE_GPU_NAME": "NVIDIA H100 80GB HBM3",
                "FAKE_GPU_CAP": "9.0",
                "FAKE_GPU_MEM_MIB": "81559",
            },
            "H100",
        ),
    ],
)
def test_bootstrap_multi_gpu_strictly_rejects_under_vram_and_disallowed_gpus(
    vmd: VmDouble,
    env_lines: dict[str, str],
    gpu_overrides: dict[str, str],
    needle: str,
) -> None:
    vmd.set_plan(duration_s=0.5, final_state="completed")
    vm = vmd.boot("vm_rej", relay_index=1, **env_lines)
    out = vmd.run(vm, **gpu_overrides)
    assert out.returncode == 3
    hb = vmd.heartbeat(vm)
    assert hb["phase"] == "failed" and hb["step"] == "gpu_check"
    assert "GPU check failed" in hb["error"] and needle in hb["error"]
    assert not (vm["boot"] / "v13_rclone.conf").exists()
    assert not (vm["work"] / "secrets" / "rclone.conf").exists()
    assert vmd.calls("uv") == []


def test_acquire_window_max_active_sessions_and_23h30m_relay(
    watcher_mod: Any, tmp_path: Path
) -> None:
    from datetime import datetime
    from zoneinfo import ZoneInfo

    tz = ZoneInfo("Europe/Madrid")
    cfg = watcher_mod.WatcherConfig(
        nodes=["f1", "f2", "f3", "f4", "f5"],
        campaign_id="test-window",
        drive_remote="gdrive2:test",
        state_dir=tmp_path / "state",
        ccu_rate=11.2,
        ccu_cap=2900.0,
        ccu_reserve=40.0,
        relay_hours=23.5,
        hard_relay_hours=23.7,
        max_session_hours=23.88,
        poll_seconds=30.0,
        new_retry_seconds=180.0,
        max_active_sessions=4,
        acquire_window="00:30-11:00",
        acquire_timezone="Europe/Madrid",
        dry_run=True,
    )
    cfg.validate()

    # Exact Europe/Madrid boundary checks
    assert cfg.in_acquire_window(datetime(2026, 12, 2, 0, 29, tzinfo=tz).timestamp()) is False
    assert cfg.in_acquire_window(datetime(2026, 12, 2, 0, 30, tzinfo=tz).timestamp()) is True
    assert cfg.in_acquire_window(datetime(2026, 12, 2, 6, 15, tzinfo=tz).timestamp()) is True
    assert cfg.in_acquire_window(datetime(2026, 12, 2, 10, 59, tzinfo=tz).timestamp()) is True
    assert cfg.in_acquire_window(datetime(2026, 12, 2, 11, 0, tzinfo=tz).timestamp()) is False
    assert cfg.in_acquire_window(datetime(2026, 12, 2, 13, 40, tzinfo=tz).timestamp()) is False

    # Outside window: 0 sessions acquired
    clock = [datetime(2026, 12, 2, 13, 40, tzinfo=tz).timestamp()]
    w = watcher_mod.Watcher(cfg, clock=lambda: clock[0])
    w.step()
    assert sum(1 for n in cfg.nodes if w.ledger.open_session(n) is not None) == 0

    # Inside window: cap strictly at max_active_sessions=4 across 5 nodes
    clock[0] = datetime(2026, 12, 2, 3, 0, tzinfo=tz).timestamp()
    for _ in range(10):
        w.step()
        clock[0] += 200.0
    assert sum(1 for n in cfg.nodes if w.ledger.open_session(n) is not None) == 4

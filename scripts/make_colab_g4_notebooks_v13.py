#!/usr/bin/env python3
"""Generate the five thin Colab G4 notebooks of the v13 campaign (one per model family).

Each notebook configures its node, runs the in-VM bootstrap, launches the campaign without
blocking, shows the kernel table of the launcher preflight, follows the run live from the
telemetry (loss, gradient norms, validation, VRAM) and lists the receipts.

They run headless with
    colab exec -s f1 --timeout 0 -f notebooks/colab_g4_v13_f1_titans.ipynb
and interactively in the browser tab printed by
    colab url -s f1

Usage:
    python scripts/make_colab_g4_notebooks_v13.py            # write the notebooks
    python scripts/make_colab_g4_notebooks_v13.py --check    # fail if they are out of date
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_DIR = REPO_ROOT / "notebooks"

# node -> (file suffix, human title)
FAMILIES: dict[str, tuple[str, str]] = {
    "f1": ("f1_titans", "F1 · Titans"),
    "f2": ("f2_holografico", "F2 · Holográfico"),
    "f3": ("f3_mmarrs_v12", "F3 · MMARRS v12"),
    "f4": ("f4_cognitivo", "F4 · Cognitivo"),
    "f5": ("f5_apex_3mem_omni", "F5 · Apex + 3MEM + Omni"),
}

# Shared helper cell. It only needs the Python standard library; matplotlib and pandas are
# used when the Colab image has them and are never required.
MONITOR_SOURCE = r'''# @title 0. Utilidades de seguimiento (no editar)
import glob
import gzip
import json
import os
import subprocess
import time

V13_WORK = os.environ.get("V13_WORK", "/content/work")
V13_BOOT_DIR = os.environ.get("V13_BOOT_DIR", "/content")
BOOTSTRAP = os.path.join(V13_BOOT_DIR, "colab_g4_bootstrap_v13.sh")
ENV_FILE = os.path.join(V13_BOOT_DIR, "v13_node.env")
TERMINAL_PHASES = ("finished", "failed", "fenced")


def read_json(path, default=None):
    try:
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return default


def read_jsonl(path):
    rows = []
    try:
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    try:
                        rows.append(json.loads(line))
                    except ValueError:
                        pass  # a line still being written
    except OSError:
        pass
    return rows


def read_env_file(path=None):
    values = {}
    try:
        with open(path or ENV_FILE, encoding="utf-8") as fh:
            for line in fh:
                key, sep, value = line.strip().partition("=")
                if sep and key.startswith("V13_"):
                    values[key] = value
    except OSError:
        pass
    return values


def write_env_file(config, path=None):
    """Write the node settings unless the watcher already uploaded them (its values win)."""
    path = path or ENV_FILE
    if os.path.exists(path):
        return read_env_file(path), False
    lines = []
    for key, value in config.items():
        if value is None or value == "":
            continue
        text = str(value)
        if not key.startswith("V13_") or "\n" in text:
            raise ValueError("unsafe setting: %s" % key)
        lines.append("%s=%s\n" % (key, text))
    with open(path, "w", encoding="utf-8") as fh:
        fh.writelines(lines)
    return read_env_file(path), True


def run_dir(settings=None):
    settings = settings or read_env_file()
    return os.path.join(
        V13_WORK, "runs", settings.get("V13_CAMPAIGN_ID", ""), settings.get("V13_NODE", "")
    )


def bootstrap(command, check=True):
    """Run one bootstrap command and stream its output into the cell."""
    if not os.path.isfile(BOOTSTRAP):
        raise FileNotFoundError(
            "Falta %s. Desde la DGX: colab upload -s <nodo> "
            "scripts/colab_g4_bootstrap_v13.sh %s" % (BOOTSTRAP, BOOTSTRAP)
        )
    proc = subprocess.Popen(
        ["bash", BOOTSTRAP, command], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
    )
    for line in proc.stdout:
        print(line, end="", flush=True)
    code = proc.wait()
    if check and code != 0:
        raise RuntimeError("bootstrap %s terminó con código %d" % (command, code))
    return code


def heartbeat():
    return read_json(os.path.join(V13_WORK, "state", "heartbeat.json"), {}) or {}


def _flatten(prefix, value, out):
    if isinstance(value, dict):
        for key, item in value.items():
            _flatten("%s.%s" % (prefix, key) if prefix else str(key), item, out)
    elif isinstance(value, bool):
        return
    elif isinstance(value, (int, float)) and value == value:
        out[prefix] = float(value)


def read_telemetry(directory, max_parts=400):
    """Read the rotating <stream>-NNNNNN.jsonl.gz parts (newest max_parts of them)."""
    records = []
    parts = sorted(glob.glob(os.path.join(directory, "*.jsonl.gz")), key=os.path.getmtime)
    for part in parts[-max_parts:]:
        stream = os.path.basename(part)[: -len(".jsonl.gz")].rsplit("-", 1)[0]
        try:
            with gzip.open(part, "rt", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        record = json.loads(line)
                    except ValueError:
                        continue
                    if isinstance(record, dict):
                        record.setdefault("_stream", stream)
                        records.append(record)
        except (OSError, EOFError):
            continue  # a part that is being rotated right now
    return records


# Validation first: a key such as val_loss belongs to the validation panel.
_GROUP_RULES = (
    ("val", lambda k: k.startswith("val") or ".val" in k or "valid" in k),
    ("loss", lambda k: k == "loss" or k.startswith("loss.") or k.endswith("_loss")),
    ("grad", lambda k: k in ("grad_norm", "preclip_norm_mean", "preclip_norm_max", "update_ratio")),
    ("vram", lambda k: k.startswith("vram_") or k.startswith("gpu_mem_")),
)


def collect_series(records):
    """Group numeric telemetry into val / loss / grad / vram series over elapsed hours."""
    series = {name: {} for name, _ in _GROUP_RULES}
    stamps = [r["ts"] for r in records if isinstance(r.get("ts"), (int, float))]
    start = min(stamps) if stamps else 0.0
    for index, record in enumerate(records):
        flat = {}
        _flatten("", {k: v for k, v in record.items() if k not in ("ts", "pid")}, flat)
        label = str(record.get("job_id") or record.get("model_id") or record.get("_stream") or "")
        stamp = record.get("ts")
        x = (float(stamp) - start) / 3600.0 if isinstance(stamp, (int, float)) else float(index)
        for key, value in flat.items():
            for name, rule in _GROUP_RULES:
                if rule(key):
                    tag = "%s %s" % (label, key) if label else key
                    series[name].setdefault(tag, []).append((x, value))
                    break
    return series


def latest_values(series):
    return {
        name: {tag: points[-1][1] for tag, points in sorted(group.items())}
        for name, group in series.items()
    }


def status_line(settings=None):
    hb = heartbeat()
    status = read_json(os.path.join(run_dir(settings), "status.json"), {}) or {}
    queue = status.get("queue") or {}
    template = "fase=%s lanzador=%s estado=%s cola=%s push=%s vram=%s/%s MiB gpu=%s%% disco=%s GiB"
    values = (
        hb.get("phase", "-"),
        hb.get("launcher_state", "-"),
        status.get("state", "-"),
        json.dumps(queue.get("counts", {}), sort_keys=True),
        hb.get("push_seq", "-"),
        hb.get("gpu_mem_used_mib", "-"),
        hb.get("gpu_mem_total_mib", "-"),
        hb.get("gpu_util_pct", "-"),
        hb.get("disk_free_gib", "-"),
    )
    return template % values


def plot_series(series, title="", path=None):
    """Draw the four panels. Returns False when matplotlib is not available."""
    try:
        import matplotlib.pyplot as plt
    except Exception:
        return False
    panels = (("loss", "Pérdidas"), ("grad", "Normas de gradiente"),
              ("val", "Validación"), ("vram", "VRAM (MB / MiB)"))
    fig, axes = plt.subplots(2, 2, figsize=(14, 8))
    for ax, (name, label) in zip(axes.ravel(), panels):
        group = series.get(name, {})
        newest = sorted(group.items(), key=lambda item: item[1][-1][0], reverse=True)[:12]
        for tag, points in sorted(newest):
            ax.plot([p[0] for p in points], [p[1] for p in points], label=tag[-48:], linewidth=1.0)
        ax.set_title(label)
        ax.set_xlabel("horas")
        ax.grid(True, alpha=0.3)
        if name in ("loss", "grad") and group:
            ax.set_yscale("symlog", linthresh=1e-3)
        if group:
            ax.legend(fontsize=6, loc="best")
        else:
            ax.text(0.5, 0.5, "sin datos todavía", ha="center", va="center", transform=ax.transAxes)
    fig.suptitle(title)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=110)
    plt.show()
    plt.close(fig)
    return True


def text_summary(series):
    lines = []
    for name, values in latest_values(series).items():
        shown = ", ".join("%s=%.4g" % (tag, value) for tag, value in list(values.items())[:6])
        lines.append("  %-5s %s" % (name, shown or "sin datos todavía"))
    return "\n".join(lines)


def follow(refresh_s=60.0, max_hours=23.0, live_plots=False, once=False, settings=None):
    """Follow the run until the bootstrap reports a terminal phase. Keeps the kernel busy."""
    deadline = time.time() + max_hours * 3600.0
    telemetry = os.path.join(run_dir(settings), "telemetry")
    png = os.path.join(V13_WORK, "state", "v13_monitor.png")
    while True:
        series = collect_series(read_telemetry(telemetry))
        stamp = time.strftime("%H:%M:%S", time.gmtime())
        line = "[%sZ] %s" % (stamp, status_line(settings))
        phase = heartbeat().get("phase")
        done = once or phase in TERMINAL_PHASES or time.time() >= deadline
        if live_plots or done:
            if live_plots:
                try:
                    from IPython.display import clear_output

                    clear_output(wait=True)
                except Exception:
                    pass
            print(line)
            target = png if os.path.isdir(os.path.dirname(png)) else None
            if not plot_series(series, title=line, path=target):
                print(text_summary(series))
        else:
            print(line)
            print(text_summary(series))
        if done:
            return phase
        time.sleep(refresh_s)


def _pick(entry, *names):
    for name in names:
        if name in entry and entry[name] is not None:
            return entry[name]
    return ""


def kernel_tables(settings=None):
    """Kernel-gate documents of the launcher, one per worker (kernels/<worker>.json).

    Falls back to the copy inside status.json and then to the receipts.
    """
    base = run_dir(settings)
    documents = []
    for path in sorted(glob.glob(os.path.join(base, "kernels", "*.json"))):
        document = read_json(path)
        if isinstance(document, dict):
            documents.append(document)
    if not documents:
        status = read_json(os.path.join(base, "status.json"), {}) or {}
        documents = [d for d in status.get("kernel_tables") or [] if isinstance(d, dict)]
    if not documents:
        for record in read_jsonl(os.path.join(base, "receipts.jsonl"))[-50:]:
            kernels = record.get("kernels")
            if isinstance(kernels, dict) and "table" in kernels:
                documents.append({"worker": record.get("worker", ""), "table": kernels["table"]})
            elif isinstance(kernels, (dict, list)) and kernels:
                documents.append({"worker": record.get("worker", ""), "table": kernels})
    return documents


def kernel_rows(settings=None):
    """One row per kernel and worker: active, parity, speed-up and the reason when it is not."""
    rows = {}
    for document in kernel_tables(settings):
        worker = str(document.get("worker", ""))
        table = document.get("table")
        if isinstance(table, dict):  # name -> entry
            named = [(k, e) for k, e in table.items() if isinstance(e, dict)]
            table = [dict(e, kernel=e.get("kernel", k)) for k, e in named]
        for entry in table if isinstance(table, list) else []:
            if not isinstance(entry, dict):
                continue
            name = _pick(entry, "kernel", "name", "id")
            if name == "":
                continue
            rows[(str(name), worker)] = {
                "kernel": str(name),
                "trabajador": worker,
                "activo": _pick(entry, "active", "activo", "enabled"),
                "estado": _pick(entry, "status", "estado"),
                "paridad": _pick(entry, "parity_ok", "parity", "paridad"),
                "error_max": _pick(entry, "max_abs_error", "max_abs_err", "max_abs_diff"),
                "aceleracion": _pick(entry, "speedup", "aceleracion", "speedup_x"),
                "motivo": _pick(entry, "reason", "detail", "fallback", "error"),
            }
    return [rows[key] for key in sorted(rows)]


def kernel_gate_rows(settings=None):
    """Verdict of the kernel gate per worker: ok, and what blocks it when it is not."""
    return [
        {
            "trabajador": document.get("worker", ""),
            "ok": document.get("ok", ""),
            "bloqueantes": ", ".join(str(b) for b in document.get("blocking") or []),
            "política": document.get("policy", ""),
            "trabajo": document.get("job_id", ""),
        }
        for document in kernel_tables(settings)
    ]


def preflight_rows(settings=None):
    status = read_json(os.path.join(run_dir(settings), "status.json"), {}) or {}
    rows = []
    for check in status.get("preflight") or []:
        if isinstance(check, dict):
            rows.append({
                "comprobación": check.get("name", "?"),
                "ok": _pick(check, "ok", "passed", "status"),
                "detalle": str(_pick(check, "detail", "reason", "error", "version"))[:100],
            })
    environment = read_json(os.path.join(V13_WORK, "state", "verify_env.json"), {}) or {}
    for check in environment.get("checks") or []:
        rows.append({
            "comprobación": "bootstrap:" + str(check.get("name")),
            "ok": check.get("ok"),
            "detalle": str(check.get("detail", ""))[:100],
        })
    return rows


def receipt_rows(settings=None, limit=200):
    rows = []
    for record in read_jsonl(os.path.join(run_dir(settings), "receipts.jsonl"))[-limit:]:
        job = record.get("job") if isinstance(record.get("job"), dict) else {}
        checkpoint = record.get("checkpoint") if isinstance(record.get("checkpoint"), dict) else {}
        rows.append({
            "modelo": _pick(job, "model_id", "job_id") or _pick(record, "model_id", "job_id"),
            "mercado": _pick(job, "market") or _pick(record, "market"),
            "estado": _pick(record, "status", "state"),
            "épocas": _pick(record, "epochs_run", "epochs"),
            "mejor_val": _pick(record, "best_val_score", "best_val"),
            "parada": _pick(record, "stop_reason"),
            "trabajador": _pick(record, "worker"),
            "sha_checkpoint": str(_pick(checkpoint, "sha256"))[:12],
        })
    return rows


def show_table(rows, empty="sin filas todavía"):
    """Show rows as a DataFrame when pandas is there, as aligned text otherwise."""
    if not rows:
        print(empty)
        return
    try:
        import pandas as pd
        from IPython.display import display

        display(pd.DataFrame(rows))
        return
    except Exception:
        pass
    columns = list(rows[0])
    widths = {c: max(len(str(c)), *(len(str(r.get(c, ""))) for r in rows)) for c in columns}
    print("  ".join(str(c).ljust(widths[c]) for c in columns))
    for row in rows:
        print("  ".join(str(row.get(c, "")).ljust(widths[c]) for c in columns))
'''

INTRO = """# MARS-TITAN v13 · Colab G4 · {title} (nodo `{node}`)

Cuaderno fino del nodo **{node}** ({suffix}). No contiene lógica científica: llama al arranque
`colab_g4_bootstrap_v13.sh` y al lanzador `scripts/run_family_campaign_v13_fp32.py`, y pinta lo
que estos dejan en disco.

**Antes de ejecutarlo** (desde la DGX, una vez por sesión; el vigilante lo hace solo):

```bash
colab upload -s {node} scripts/colab_g4_bootstrap_v13.sh /content/colab_g4_bootstrap_v13.sh
colab upload -s {node} <rclone_solo_gdrive.conf> /content/v13_rclone.conf
```

**Sin navegador:**

```bash
colab exec -s {node} --timeout 0 --env V13_CAMPAIGN_ID=<id> --env V13_CCU_RATE=<tarifa> \
  --env V13_CCU_BUDGET=<tope> -f notebooks/colab_g4_v13_{suffix}.ipynb
```

**En el navegador:** `colab url -s {node}` abre Colab conectado a la misma máquina; sube este
cuaderno y ejecuta las celdas 0, 1 y 5 con `LIVE_PLOTS = True` para ver las gráficas en vivo
(las celdas 2 y 3 son idempotentes: si la campaña ya corre, no la relanzan).

Reglas que el arranque hace cumplir: GPU RTX PRO 6000 (capacidad 12.0, >= 88 GB), FP32 estricto
(sin TF32 ni autocast), datos anteriores a 2024-01-01 verificados con SHA-256 en el SSD local
(nunca Drive montado), kernels Triton y librería nativa propios, y resultados enviados a Drive
cada 5 minutos con confirmación atómica.
"""

CONFIG_CELL = """# @title 1. Configuración del nodo
NODE = "__NODE__"
CONFIG = {
    "V13_NODE": NODE,
    "V13_CAMPAIGN_ID": os.environ.get("V13_CAMPAIGN_ID", "v13-launch"),
    "V13_DRIVE_REMOTE": os.environ.get("V13_DRIVE_REMOTE", "gdrive:mars-titan-v13"),
    "V13_HARDWARE": "rtx_pro_6000",
    "V13_RELAY_HOURS": os.environ.get("V13_RELAY_HOURS", "22.5"),
    "V13_RELAY_INDEX": os.environ.get("V13_RELAY_INDEX", "1"),
    "V13_WORKERS": os.environ.get("V13_WORKERS", ""),
    "V13_CCU_RATE": os.environ.get("V13_CCU_RATE", ""),
    "V13_CCU_BUDGET": os.environ.get("V13_CCU_BUDGET", ""),
}
SETTINGS, written = write_env_file(CONFIG)
if SETTINGS.get("V13_NODE") != NODE:
    message = "Este cuaderno es del nodo %s y la máquina está configurada como %s"
    raise RuntimeError(message % (NODE, SETTINGS.get("V13_NODE")))
origin = "escritos ahora" if written else "ya presentes (los subió el vigilante y mandan)"
print("Ajustes %s en %s:" % (origin, ENV_FILE))
for key in sorted(SETTINGS):
    print("  %s=%s" % (key, SETTINGS[key]))
"""

BOOT_CELL = """# @title 2. Arranque: GPU, rclone, código, datos, entorno, kernels y MPS
# Idempotente: lo ya hecho no se repite y, si la campaña ya corre, no toca nada.
bootstrap("prepare")
print(status_line(SETTINGS))
"""

LAUNCH_CELL = """# @title 3. Lanzamiento de la campaña (no bloquea)
# El lanzador queda en segundo plano con su registro en /content/work/logs/launcher.log y un
# supervisor que envía los resultados a Drive cada 5 minutos.
bootstrap("launch")
time.sleep(float(os.environ.get("V13_LAUNCH_SETTLE_S", "5")))
hb = heartbeat()
summary = "fase=%s | lanzador=%s | horas hasta el relevo=%s"
print(summary % (hb.get("phase"), hb.get("launcher_state"), hb.get("relay_hours")))
"""

KERNEL_CELL = """# @title 4. Kernels propios y preflight del lanzador
# El lanzador publica la tabla de kernels (activo, paridad, aceleración) al acabar su preflight.
wait_until = time.time() + float(os.environ.get("V13_KERNEL_WAIT_S", "600"))
rows = kernel_rows(SETTINGS)
while not rows and time.time() < wait_until and heartbeat().get("phase") not in TERMINAL_PHASES:
    time.sleep(15)
    rows = kernel_rows(SETTINGS)
show_table(rows, empty="El lanzador aún no ha publicado su tabla de kernels: repite esta celda.")
print()
show_table(kernel_gate_rows(SETTINGS), empty="sin veredicto de la puerta de kernels todavía")
print()
show_table(preflight_rows(SETTINGS), empty="sin comprobaciones de preflight todavía")
print()
print("Entorno de kernels que recibe el lanzador:")
try:
    with open(os.path.join(V13_WORK, "state", "launcher.env"), encoding="utf-8") as fh:
        print("".join("  " + line for line in fh), end="")
except OSError:
    print("  (el arranque aún no lo ha escrito)")
"""

FOLLOW_CELL = """# @title 5. Seguimiento en vivo: pérdidas, gradientes, validación y VRAM
# En el navegador pon LIVE_PLOTS = True para ver las gráficas refrescarse. Con colab exec se
# imprime una línea por refresco y la gráfica final; la última imagen queda también en
# /content/work/state/v13_monitor.png. La celda mantiene ocupado el kernel hasta el final.
LIVE_PLOTS = os.environ.get("V13_LIVE_PLOTS", "0") == "1"
REFRESH_S = float(os.environ.get("V13_REFRESH_S", "60"))
FOLLOW_MAX_HOURS = float(os.environ.get("V13_FOLLOW_MAX_HOURS", "23"))
final_phase = follow(
    refresh_s=REFRESH_S, max_hours=FOLLOW_MAX_HOURS, live_plots=LIVE_PLOTS, settings=SETTINGS
)
print("Fase final:", final_phase)
"""

RECEIPTS_CELL = """# @title 6. Recibos y cierre
show_table(receipt_rows(SETTINGS), empty="sin recibos todavía")
hb = heartbeat()
print()
summary = "fase=%s | lanzador=%s | envío final confirmado=%s"
print(summary % (hb.get("phase"), hb.get("launcher_state"), hb.get("final_push_ok")))
if hb.get("phase") == "finished" and hb.get("final_push_ok"):
    print("Resultados confirmados en Drive. Libera la máquina con: colab stop -s %s" % NODE)
    if os.environ.get("V13_AUTO_UNASSIGN", "0") == "1":
        from google.colab import runtime

        runtime.unassign()
else:
    print("ATENCIÓN: el envío final a Drive no está confirmado; NO pares la máquina todavía.")
"""


def _cell(kind: str, node: str, index: int, source: str) -> dict:
    cell_id = hashlib.sha1(f"colab_g4_v13:{node}:{index}".encode()).hexdigest()[:12]
    cell: dict = {
        "cell_type": kind,
        "id": cell_id,
        "metadata": {},
        "source": source.splitlines(keepends=True),
    }
    if kind == "code":
        cell["execution_count"] = None
        cell["outputs"] = []
    return cell


def notebook_path(node: str) -> Path:
    return NOTEBOOK_DIR / f"colab_g4_v13_{FAMILIES[node][0]}.ipynb"


def code_cells(node: str) -> list[str]:
    """Source of the code cells of one notebook, in execution order."""
    return [
        MONITOR_SOURCE,
        CONFIG_CELL.replace("__NODE__", node),
        BOOT_CELL,
        LAUNCH_CELL,
        KERNEL_CELL,
        FOLLOW_CELL,
        RECEIPTS_CELL,
    ]


def build_notebook(node: str) -> dict:
    suffix, title = FAMILIES[node]
    cells = [_cell("markdown", node, 0, INTRO.format(node=node, suffix=suffix, title=title))]
    for index, source in enumerate(code_cells(node), start=1):
        cells.append(_cell("code", node, index, source))
    return {
        "cells": cells,
        "metadata": {
            "accelerator": "GPU",
            "colab": {"gpuType": "G4", "provenance": []},
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def render(node: str) -> str:
    return json.dumps(build_notebook(node), ensure_ascii=False, indent=1, sort_keys=True) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="only verify the files on disk")
    args = parser.parse_args(argv)
    stale = []
    for node in FAMILIES:
        path = notebook_path(node)
        text = render(node)
        if args.check:
            if not path.is_file() or path.read_text(encoding="utf-8") != text:
                stale.append(path.name)
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        print(f"wrote {path.relative_to(REPO_ROOT)}")
    if stale:
        print("out of date: " + ", ".join(stale), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

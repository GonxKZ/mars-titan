#!/usr/bin/env python3
"""Safe Isolated-Copy Parallel AST Mutation Testing Engine for Master v10 Core Logic.

NEVER mutates files in the live workspace (100% safe while GPU/data pipelines run).
Creates temporary mutated copies of target modules, prepends them to `PYTHONPATH`,
runs the targeted pytest suite per mutant in parallel, and reports exact Killed vs
Survived mutants + Mutation Score (target >= 85-90%+).
"""

from __future__ import annotations

import argparse
import ast
import copy
import json
import os
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
REPO_SRC = REPO_ROOT / "src"


@dataclass(frozen=True)
class MutantSpec:
    mutant_id: int
    rel_module: str
    lineno: int
    desc: str
    mutated_source: str


def _generate_focused_mutants(
    src_path: Path,
    rel_module: str,
    target_functions: set[str],
    start_id: int = 1,
) -> list[MutantSpec]:
    """Generate high-value AST mutants (relational, causal-shift, boolean, arithmetic, seal)."""
    source = src_path.read_text(encoding="utf-8")
    tree = ast.parse(source)
    mutants: list[MutantSpec] = []
    mid = start_id

    # Locate AST nodes ONLY inside the target core logic functions
    fn_nodes: list[ast.FunctionDef] = [
        n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name in target_functions
    ]
    allowed_lines: set[int] = set()
    for fn in fn_nodes:
        if hasattr(fn, "lineno") and hasattr(fn, "end_lineno") and fn.end_lineno:
            allowed_lines.update(range(fn.lineno, fn.end_lineno + 1))

    cmp_swaps: dict[type[ast.cmpop], tuple[type[ast.cmpop], str]] = {
        ast.Lt: (ast.LtE, "< -> <="),
        ast.LtE: (ast.Lt, "<= -> <"),
        ast.Gt: (ast.GtE, "> -> >="),
        ast.GtE: (ast.Gt, ">= -> >"),
        ast.Eq: (ast.NotEq, "== -> !="),
        ast.NotEq: (ast.Eq, "!= -> =="),
    }
    bin_swaps: dict[type[ast.operator], tuple[type[ast.operator], str]] = {
        ast.Add: (ast.Sub, "+ -> -"),
        ast.Sub: (ast.Add, "- -> +"),
        ast.Mult: (ast.Div, "* -> /"),
    }

    # Walk with index paths so each mutant cleanly mutates ONE single AST node
    all_nodes = list(ast.walk(tree))
    for idx, node in enumerate(all_nodes):
        ln = getattr(node, "lineno", -1)
        if ln not in allowed_lines:
            continue

        # 1. Relational operator mutations (critical for seal boundaries & causal cutoffs!)
        if isinstance(node, ast.Compare) and len(node.ops) == 1:
            op_t = type(node.ops[0])
            if op_t in cmp_swaps:
                new_op_cls, label = cmp_swaps[op_t]
                t_copy = copy.deepcopy(tree)
                target = list(ast.walk(t_copy))[idx]
                assert isinstance(target, ast.Compare)
                target.ops[0] = new_op_cls()
                mutants.append(
                    MutantSpec(mid, rel_module, ln, f"CMP({label})", ast.unparse(t_copy))
                )
                mid += 1

        # 2. Causal shift(1) -> shift(0) lookahead injection!
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "shift"
            and len(node.args) == 1
            and isinstance(node.args[0], ast.Constant)
            and node.args[0].value == 1
        ):
            t_copy = copy.deepcopy(tree)
            target = list(ast.walk(t_copy))[idx]
            assert isinstance(target, ast.Call)
            target.args[0] = ast.Constant(value=0)
            mutants.append(
                MutantSpec(
                    mid, rel_module, ln, "CAUSAL_LEAK(shift(1)->shift(0))", ast.unparse(t_copy)
                )
            )
            mid += 1

        # 3. Boolean operator mutations (and <-> or)
        elif isinstance(node, ast.BoolOp):
            new_op = ast.Or() if isinstance(node.op, ast.And) else ast.And()
            label = "and -> or" if isinstance(node.op, ast.And) else "or -> and"
            t_copy = copy.deepcopy(tree)
            target = list(ast.walk(t_copy))[idx]
            assert isinstance(target, ast.BoolOp)
            target.op = new_op
            mutants.append(MutantSpec(mid, rel_module, ln, f"BOOL({label})", ast.unparse(t_copy)))
            mid += 1

        # 4. Arithmetic operator mutations on key formulas
        elif isinstance(node, ast.BinOp) and type(node.op) in bin_swaps:
            # Skip string concatenation / Path division heuristics
            if isinstance(node.left, ast.Constant) and isinstance(node.left.value, str):
                continue
            if isinstance(node.right, ast.Constant) and isinstance(node.right.value, str):
                continue
            new_op_cls, label = bin_swaps[type(node.op)]
            t_copy = copy.deepcopy(tree)
            target = list(ast.walk(t_copy))[idx]
            assert isinstance(target, ast.BinOp)
            target.op = new_op_cls()
            mutants.append(MutantSpec(mid, rel_module, ln, f"ARITH({label})", ast.unparse(t_copy)))
            mid += 1

    return mutants


def _eval_one_mutant(
    mutant: MutantSpec,
    test_files: list[str],
    timeout_s: int = 25,
) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix=f"mut_{mutant.mutant_id}_") as td:
        tmp_src = Path(td)
        # Shadow ONLY the single mutated module inside an isolated package overlay!
        mod_dst = tmp_src / mutant.rel_module
        mod_dst.parent.mkdir(parents=True, exist_ok=True)
        # Create lightweight namespace-forwarding __init__.py? No: copy the package tree!
        pkg_root = REPO_SRC / "mars_titan"
        # Hardlink-copy mars_titan package structure (<2ms, 0 disk!) and overwrite ONLY 1 file
        for p in pkg_root.rglob("*.py"):
            rel = p.relative_to(REPO_SRC)
            dst_p = tmp_src / rel
            dst_p.parent.mkdir(parents=True, exist_ok=True)
            os.link(p, dst_p)
        if mod_dst.exists():
            mod_dst.unlink()
        mod_dst.write_text(mutant.mutated_source, encoding="utf-8")

        # Write a pytest conftest overlay / sitecustomize that forces tmp_src at sys.path[0]
        # BEFORE pyproject.toml's pythonpath=['src'] or editable .pth files can shadow it!
        mod_import_name = mutant.rel_module[:-3].replace("/", ".")
        (tmp_src / "sitecustomize.py").write_text(
            "import sys\n"
            f"p = {str(tmp_src)!r}\n"
            "if p in sys.path:\n"
            "    sys.path.remove(p)\n"
            "sys.path.insert(0, p)\n",
            encoding="utf-8",
        )
        # Pre-check in the same subprocess via a tiny pytest plugin hook (-p) so even if
        # pytest prepends src/, we immediately re-prioritize tmp_src AND fail-closed if shadowed!
        (tmp_src / "_mut_force_path.py").write_text(
            "import importlib, sys\n"
            "from pathlib import Path\n"
            f"_TMP = {str(tmp_src.resolve())!r}\n"
            f"_MOD = {mod_import_name!r}\n"
            "def pytest_configure(config):\n"
            "    sys.path[:] = [_TMP] + [x for x in sys.path if x != _TMP]\n"
            "    m = importlib.import_module(_MOD)\n"
            "    mp = Path(m.__file__).resolve()\n"
            "    if not str(mp).startswith(_TMP):\n"
            "        raise RuntimeError(f'MUTANT SHADOWED: {mp} not in {_TMP}')\n",
            encoding="utf-8",
        )

        env = dict(os.environ)
        env["PYTHONPATH"] = f"{tmp_src}:{REPO_ROOT / 'scripts'}"
        env["HYPOTHESIS_PROFILE"] = "fast"
        cmd = [
            sys.executable,
            "-m",
            "pytest",
            "-p",
            "no:cov",
            "-p",
            "_mut_force_path",
            "-o",
            f"pythonpath={tmp_src} {REPO_ROOT / 'scripts'}",
            "-q",
            "-x",
            "--no-header",
            "--tb=no",
            *test_files,
        ]
        try:
            proc = subprocess.run(
                cmd,
                cwd=str(REPO_ROOT),
                env=env,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=timeout_s,
                check=False,
            )
            killed = proc.returncode != 0
            status = "KILLED" if killed else "SURVIVED"
        except subprocess.TimeoutExpired:
            status = "KILLED_TIMEOUT"
            killed = True

    return {
        "mutant_id": mutant.mutant_id,
        "module": mutant.rel_module,
        "lineno": mutant.lineno,
        "desc": mutant.desc,
        "status": status,
        "killed": killed,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Safe Parallel AST Mutation Testing for Master v10")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-mutants", type=int, default=120)
    ap.add_argument("--out-json", default="")
    ns = ap.parse_args()

    t0 = time.perf_counter()
    targets: list[tuple[str, set[str]]] = [
        (
            "mars_titan/data/master_multimodal_fusion_v10_sota.py",
            {
                "smooth_bound_fp32",
                "causal_expanding_zscore_1d",
                "causal_cross_sectional_zscore_2d",
                "compute_causal_sector_policy_betas",
            },
        ),
        (
            "mars_titan/data/hierarchical_news_sector_engine_v10.py",
            {
                "_lag_ym_by_1_month",
                "compute_leave_one_out_sector_spillover",
            },
        ),
        (
            "mars_titan/data/financial_news_lake_v10.py",
            {
                "score_financial_headline_en",
                "score_financial_headline_cn",
                "assign_causal_effective_session",
            },
        ),
        (
            "mars_titan/data/dual_complete_datasets_v10.py",
            {
                "prepend_continuous_century_to_splits",
            },
        ),
        (
            "mars_titan/models/mmarrs/century_pretraining_v10.py",
            {
                "run_century_stage1_pretraining",
            },
        ),
    ]
    test_files = [
        "tests/data/test_v10_mutation_killer_boundaries.py",
        "tests/data/test_v10_differential_oracle.py",
        "tests/data/test_v10_adversarial_fuzz.py",
        "tests/data/test_dual_complete_datasets_v10.py",
        "tests/data/test_master_multimodal_fusion_v10_sota.py",
        "tests/data/test_hierarchical_news_sector_engine_v10.py",
        "tests/data/test_financial_news_lake_v10.py",
        "tests/models/test_century_pretraining_v10.py",
    ]

    mutants: list[MutantSpec] = []
    next_id = 1
    for rel_mod, fns in targets:
        m_list = _generate_focused_mutants(REPO_SRC / rel_mod, rel_mod, fns, start_id=next_id)
        mutants.extend(m_list)
        next_id += len(m_list)

    if ns.max_mutants > 0 and len(mutants) > ns.max_mutants:
        # Deterministic even sample across all modules
        stride = max(1, len(mutants) // ns.max_mutants)
        mutants = mutants[::stride][: ns.max_mutants]

    print(
        f"[MUTATION] Evaluating {len(mutants)} AST mutants across {len(targets)} core v10 modules "
        f"(workers={ns.workers}, isolated temp copies — 0 workspace mutation)...",
        flush=True,
    )
    results: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max(1, int(ns.workers))) as ex:
        futs = [ex.submit(_eval_one_mutant, m, test_files) for m in mutants]
        for fut in as_completed(futs):
            results.append(fut.result())

    results.sort(key=lambda r: r["mutant_id"])
    killed = sum(1 for r in results if r["killed"])
    total = len(results)
    score = round(100.0 * killed / max(1, total), 2)
    survived = [r for r in results if not r["killed"]]

    report = {
        "total_mutants": total,
        "killed": killed,
        "survived_count": len(survived),
        "mutation_score_pct": score,
        "wall_s": round(time.perf_counter() - t0, 1),
        "survived": survived,
    }
    if ns.out_json:
        Path(ns.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(ns.out_json).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

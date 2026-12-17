"""CPU-only verification suite for Phase 2 Cloud G4 / Colab G4 / B200 A4 & Transfer Package."""

from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
CLOUD_LAUNCHER = REPO_ROOT / "scripts" / "launch_v15_cloud_and_colab_autosize.sh"
GCP_WRAPPER = REPO_ROOT / "scripts" / "launch_v15_blackwell_gcp_dgx_autosize.sh"
MPS_LAUNCHER = REPO_ROOT / "scripts" / "launch_colab_rtx_pro_6000_mps.sh"
RANK_WORKER = REPO_ROOT / "scripts" / "launch_v15_rank_worker.py"
TRANSFER_CLI = REPO_ROOT / "scripts" / "blackwell_transfer_package.py"
NOTEBOOK_PATH = REPO_ROOT / "notebooks" / "mars_titan_v15_colab_and_gcp_master.ipynb"


def _cpu_env() -> dict[str, str]:
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    return env


def test_bash_syntax_and_zero_bare_asserts_in_phase2_scripts() -> None:
    """All bash launchers pass `bash -n`; Phase 2 Python scripts contain 0 bare `assert`s."""
    for sh_path in (CLOUD_LAUNCHER, GCP_WRAPPER, MPS_LAUNCHER):
        proc = subprocess.run(
            ["bash", "-n", str(sh_path)], capture_output=True, text=True, check=False
        )
        assert proc.returncode == 0, f"bash -n failed on {sh_path.name}: {proc.stderr}"

    for py_path in (RANK_WORKER, TRANSFER_CLI):
        tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
        bare = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Assert)]
        assert bare == [], f"Bare assert forbidden in {py_path.name}: lines {bare}"


@pytest.mark.parametrize(
    "bad_hw",
    ["h100_80gb", "sm_90", "h200", "a100", "sm_80", "sm_89", "rtx_5060", "rtx_5090", "cpu"],
)
def test_cloud_launcher_rejects_hopper_ada_ampere_consumer_skus_and_cpu(bad_hw: str) -> None:
    """Cloud/Colab launcher MUST reject non-Blackwell & unverified consumer SKUs fail-closed."""
    proc = subprocess.run(
        [
            "bash",
            str(CLOUD_LAUNCHER),
            "--hardware",
            bad_hw,
            "--dry-run",
            "--allow-cpu-dry-run",
        ],
        env=_cpu_env(),
        capture_output=True,
        text=True,
        check=False,
        timeout=20,
    )
    assert proc.returncode == 2, f"{bad_hw}: rc={proc.returncode} stderr={proc.stderr}"
    assert "PROHIBIDO" in proc.stderr


def test_cloud_launcher_forbids_allow_cpu_without_dry_run_and_mode_b_data_root(
    tmp_path: Path,
) -> None:
    """--allow-cpu-dry-run without --dry-run and Mode B --data-root tokens MUST fail closed."""
    p_cpu = subprocess.run(
        [
            "bash",
            str(CLOUD_LAUNCHER),
            "--hardware",
            "g4-standard-48",
            "--stage",
            "preflight",
            "--allow-cpu-dry-run",
            "--out-dir",
            str(tmp_path / "no_dry"),
        ],
        env=_cpu_env(),
        capture_output=True,
        text=True,
        check=False,
        timeout=20,
    )
    assert p_cpu.returncode == 2
    assert "solo está permitido junto con --dry-run" in p_cpu.stderr

    p_modeb = subprocess.run(
        [
            "bash",
            str(CLOUD_LAUNCHER),
            "--hardware",
            "g4-standard-48",
            "--stage",
            "preflight",
            "--data-root",
            str(tmp_path / "holdout_2024_leak"),
            "--out-dir",
            str(tmp_path / "modeb_out"),
            "--dry-run",
            "--allow-cpu-dry-run",
        ],
        env=_cpu_env(),
        capture_output=True,
        text=True,
        check=False,
        timeout=20,
    )
    assert p_modeb.returncode != 0
    assert "SealViolationError" in p_modeb.stderr


def test_cloud_launcher_dry_run_all_4_blackwell_profiles_and_g4_96_disjoint_ranks(
    tmp_path: Path,
) -> None:
    """All 4 Blackwell targets produce valid atomic preflight JSONs, unique caches, & 2-GPU plan."""
    cache_keys: dict[str, str] = {}
    for hw_flag, exp_arch, exp_gpus in [
        ("rtx_5050", "sm_120_rtx5050", 1),
        ("g4-standard-48", "sm_120", 1),
        ("g4-standard-96", "sm_120", 2),
        ("a4-highgpu", "sm_100", 1),
    ]:
        out_dir = tmp_path / hw_flag.replace("-", "_")
        proc = subprocess.run(
            [
                "bash",
                str(CLOUD_LAUNCHER),
                "--dataset",
                "ds2",
                "--hardware",
                hw_flag,
                "--stage",
                "train_certify",
                "--market",
                "ALL",
                "--families",
                "F1,F2,F3,F4",
                "--seeds",
                "42",
                "--data-root",
                str(tmp_path / "mode_a_data"),
                "--out-dir",
                str(out_dir),
                "--dry-run",
                "--allow-cpu-dry-run",
            ],
            env=_cpu_env(),
            capture_output=True,
            text=True,
            check=False,
            timeout=45,
        )
        assert proc.returncode == 0, f"{hw_flag} failed:\n{proc.stdout}\n{proc.stderr}"
        pf = json.loads((out_dir / "v15_preflight_hardware_ds2.json").read_text(encoding="utf-8"))
        assert pf["cache_arch"] == exp_arch
        assert pf["num_gpus"] == exp_gpus
        assert pf["ieee_fp32_verified"] is True
        assert pf["enable_reflect_ftz"] is False
        assert pf["mode_a_seal_verified"] is True
        cache_keys[hw_flag] = pf["cache_key"]

    # Device-separated cache keys MUST NEVER collide across RTX 5050, RTX PRO 6000, and B200
    assert cache_keys["rtx_5050"] != cache_keys["g4-standard-48"]
    assert cache_keys["g4-standard-48"] != cache_keys["a4-highgpu"]
    assert cache_keys["rtx_5050"] != cache_keys["a4-highgpu"]

    # g4-standard-96 MUST partition all 8 (market x family x seed) jobs strictly disjointly
    r0 = json.loads((tmp_path / "g4_standard_96" / "rank0" / "rank_plan.json").read_text("utf-8"))
    r1 = json.loads((tmp_path / "g4_standard_96" / "rank1" / "rank_plan.json").read_text("utf-8"))
    j0 = {(j["market"], j["family"], j["seed"]) for j in r0["assigned_jobs"]}
    j1 = {(j["market"], j["family"], j["seed"]) for j in r1["assigned_jobs"]}
    assert len(j0) == 4 and len(j1) == 4
    assert j0.isdisjoint(j1)

    # Lock #146 Defect #1: EVERY command emitted in rank_plan.json MUST parse cleanly via
    # train_and_certify_5families_fp32.parse_args(...) with canonical EXTENDED_CHAMPION_ORDER IDs!
    trainer_path = REPO_ROOT / "scripts" / "train_and_certify_5families_fp32.py"
    spec = importlib.util.spec_from_file_location("_trainer_cli_check", trainer_path)
    assert spec is not None and spec.loader is not None
    trainer_mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = trainer_mod
    spec.loader.exec_module(trainer_mod)
    valid_champs = set(trainer_mod.EXTENDED_CHAMPION_ORDER)
    for plan in (r0, r1):
        for cmd in plan["commands"]:
            ns = trainer_mod.parse_args(cmd[2:])
            assert ns.precision == "fp32_strict"
            assert ns.v15_dataset_world == "ds2"
            assert ns.champions in valid_champs, f"Unmapped champion: {ns.champions}"

    # Direct rank_worker invocation with Mode B token MUST fail closed (SealViolationError)
    p_rw_modeb = subprocess.run(
        [
            sys.executable,
            str(RANK_WORKER),
            "--dataset",
            "ds2",
            "--data-root",
            str(tmp_path / "holdout_2024_leak"),
            "--out-dir",
            str(tmp_path / "rw_out"),
            "--dry-run",
            "--allow-cpu-dry-run",
        ],
        env=_cpu_env(),
        capture_output=True,
        text=True,
        check=False,
        timeout=20,
    )
    assert p_rw_modeb.returncode != 0
    assert "SealViolationError" in p_rw_modeb.stderr


def test_mps_launcher_closes_tf32_optin_and_uses_blackwell_only_gate() -> None:
    """launch_colab_rtx_pro_6000_mps.sh closes tf32_optin, rejects H100, and drops user hardcode."""
    src = MPS_LAUNCHER.read_text(encoding="utf-8")
    assert "/home/gonzalo" not in src
    assert "assert_blackwell_hardware_only" in src
    assert 'NVIDIA_TF32_OVERRIDE="1"' not in src

    p_tf32 = subprocess.run(
        ["bash", str(MPS_LAUNCHER), "--precision", "tf32_optin", "--dry-run"],
        env=_cpu_env(),
        capture_output=True,
        text=True,
        check=False,
        timeout=20,
    )
    assert p_tf32.returncode == 2
    assert "Strict IEEE-754 FP32 violation" in p_tf32.stderr

    p_h100 = subprocess.run(
        ["bash", str(MPS_LAUNCHER), "--hardware", "h100_80gb", "--dry-run"],
        env=_cpu_env(),
        capture_output=True,
        text=True,
        check=False,
        timeout=20,
    )
    assert p_h100.returncode == 2
    assert "Invalid --hardware" in p_h100.stderr


def test_colab_master_notebook_valid_json_g4_blackwell_mode_a_and_zero_a100_h100() -> None:
    """Master Colab/GCP notebook enforces G4 Blackwell, ModeAAllowlist, relay, 0 A100/H100."""
    raw = NOTEBOOK_PATH.read_text(encoding="utf-8")
    nb = json.loads(raw)

    assert nb["metadata"]["accelerator"] == "GPU"
    assert nb["metadata"]["colab"]["gpuType"] == "G4"
    for forbidden in ("A100", "H100", "sm_90"):
        assert forbidden not in raw, f"Forbidden legacy hardware token {forbidden!r} in notebook"

    all_code: list[str] = []
    for idx, cell in enumerate(nb["cells"]):
        if cell.get("cell_type") != "code":
            continue
        code = "".join(cell.get("source", []))
        tree = ast.parse(code, filename=f"{NOTEBOOK_PATH.name}:cell{idx}")
        bare = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Assert)]
        assert bare == [], f"Notebook cell {idx} contains bare assert at lines {bare}"
        all_code.append(code)

    joined = "\n".join(all_code)
    assert "allowlist.entries" not in joined, "ModeAAllowlist has no .entries attribute"
    for required_token in (
        "assert_blackwell_hardware_only",
        "enforce_strict_ieee_fp32_knobs",
        "build_inductor_cache_key",
        "ModeAAllowlist",
        "allowed_relpaths",
        "quarantined_relpaths",
        "--files-from",
        "blackwell_transfer_package.py",
        "_SYNC_OK.json",
        "runtime.unassign()",
        "NVIDIA_TF32_OVERRIDE",
    ):
        assert required_token in joined, f"Missing required contract token {required_token!r}"


def test_transfer_package_export_verify_roundtrip_and_tamper_kills(tmp_path: Path) -> None:
    """Transfer Package passes clean round-trip AND fails closed (exit 3) on all 4 tampers."""
    bundle_dir = tmp_path / "bundle_clean"
    report_ok = tmp_path / "report_ok.json"

    p_exp = subprocess.run(
        [
            sys.executable,
            str(TRANSFER_CLI),
            "export",
            "--dest-hardware",
            "g4-standard-48",
            "--out-dir",
            str(bundle_dir),
            "--allow-cpu",
            "--allow-dirty-dev",
        ],
        env=_cpu_env(),
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert p_exp.returncode == 0, f"export failed:\n{p_exp.stdout}\n{p_exp.stderr}"

    p_ver = subprocess.run(
        [
            sys.executable,
            str(TRANSFER_CLI),
            "verify",
            "--bundle",
            str(bundle_dir),
            "--report",
            str(report_ok),
            "--allow-cpu",
            "--strict-commit",
        ],
        env=_cpu_env(),
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert p_ver.returncode == 0, f"verify failed:\n{p_ver.stdout}\n{p_ver.stderr}"
    rep = json.loads(report_ok.read_text(encoding="utf-8"))
    assert rep["passed"] is True
    assert rep["failures"] == []
    assert rep["details"]["fm8_us_bleed"] == 0.0
    assert rep["details"]["d02_nan_mask_diff"] == 0.0
    assert rep["details"]["within_device_resume_diff"] == 0.0
    assert rep["details"]["within_device_resume_max_ulp"] == 0
    assert rep["details"]["subnormals"]["exp2_m127"]["expected_hex"] == "0x00400000"
    assert rep["details"]["subnormals"]["exp2_m127"]["gradual_underflow_survived"] is True
    assert len(rep["details"]["world_stepper_sha256"]) == 64

    # Tamper 1: 1-byte flip in last_checkpoint.pt -> exit 3 (TAMPERED_FILE)
    b_flip = tmp_path / "bundle_flip"
    shutil.copytree(bundle_dir, b_flip)
    ck = b_flip / "checkpoints" / "last_checkpoint.pt"
    raw_b = bytearray(ck.read_bytes())
    raw_b[-1] ^= 0xFF
    ck.write_bytes(bytes(raw_b))
    p_t1 = subprocess.run(
        [sys.executable, str(TRANSFER_CLI), "verify", "--bundle", str(b_flip), "--allow-cpu"],
        env=_cpu_env(),
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert p_t1.returncode == 3
    assert "TAMPERED_FILE" in p_t1.stdout

    # Tamper 2: Missing transfer_manifest.json.sha256 -> exit 3
    b_nosha = tmp_path / "bundle_nosha"
    shutil.copytree(bundle_dir, b_nosha)
    (b_nosha / "transfer_manifest.json.sha256").unlink()
    p_t2 = subprocess.run(
        [sys.executable, str(TRANSFER_CLI), "verify", "--bundle", str(b_nosha), "--allow-cpu"],
        env=_cpu_env(),
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert p_t2.returncode == 3
    assert "TRANSFER_MISSING_SHA256" in p_t2.stdout

    # Tamper 3: Mode B path token in bundle directory -> exit 3 (SealViolationError)
    b_modeb = tmp_path / "bundle_holdout_2024"
    shutil.copytree(bundle_dir, b_modeb)
    p_t3 = subprocess.run(
        [sys.executable, str(TRANSFER_CLI), "verify", "--bundle", str(b_modeb), "--allow-cpu"],
        env=_cpu_env(),
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert p_t3.returncode == 3
    assert "SealViolationError" in p_t3.stdout

    def _h(p: Path) -> str:
        return hashlib.sha256(p.read_bytes()).hexdigest()

    def _reseal(bdir: Path, rels: tuple[str, ...]) -> None:
        mpath = bdir / "transfer_manifest.json"
        mdata = json.loads(mpath.read_text(encoding="utf-8"))
        for rel in rels:
            fp = bdir / rel
            if not rel.endswith(".sha256") and Path(f"{fp}.sha256").is_file():
                Path(f"{fp}.sha256").write_text(f"{_h(fp)}  {fp.name}\n", encoding="utf-8")
                mdata["files"][f"{rel}.sha256"]["sha256"] = _h(Path(f"{fp}.sha256"))
            mdata["files"][rel]["sha256"] = _h(fp)
        mpath.write_text(json.dumps(mdata, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        Path(f"{mpath}.sha256").write_text(f"{_h(mpath)}  {mpath.name}\n", encoding="utf-8")

    # Tamper 4: Re-sealed Mode B epoch_day >= 19723 in slice -> exit 3 (SealViolationError)
    b_day = tmp_path / "bundle_bad_day"
    shutil.copytree(bundle_dir, b_day)
    sl_path = b_day / "reference_inputs" / "mode_a_causal_slice.npz"
    sl_data = dict(np.load(sl_path, allow_pickle=False))
    sl_data["epoch_days"] = np.array([19722, 19723], dtype=np.int64)
    np.savez(sl_path, **sl_data)
    _reseal(b_day, ("reference_inputs/mode_a_causal_slice.npz",))

    p_t4 = subprocess.run(
        [sys.executable, str(TRANSFER_CLI), "verify", "--bundle", str(b_day), "--allow-cpu"],
        env=_cpu_env(),
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert p_t4.returncode == 3
    assert "SealViolationError" in p_t4.stdout

    # Tamper 5 (#146 Defect #3): NaN in re-sealed golden array/scalar MUST fail closed (exit 3)
    b_nan = tmp_path / "bundle_nan_poison"
    shutil.copytree(bundle_dir, b_nan)
    g_npz_p = b_nan / "expected_outputs" / "parity_golden.npz"
    g_arr = dict(np.load(g_npz_p, allow_pickle=False))
    g_arr["alpha_sft"] = g_arr["alpha_sft"].copy()
    g_arr["alpha_sft"][0, 0] = np.nan
    np.savez(g_npz_p, **g_arr)
    g_json_p = b_nan / "expected_outputs" / "parity_golden.json"
    g_sc = json.loads(g_json_p.read_text(encoding="utf-8"))
    g_sc["loss_sft"] = float("nan")
    g_json_p.write_text(json.dumps(g_sc, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    _reseal(b_nan, ("expected_outputs/parity_golden.npz", "expected_outputs/parity_golden.json"))
    p_t5 = subprocess.run(
        [sys.executable, str(TRANSFER_CLI), "verify", "--bundle", str(b_nan), "--allow-cpu"],
        env=_cpu_env(),
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert p_t5.returncode == 3
    assert "NONFINITE_ARRAY(alpha_sft)" in p_t5.stdout
    assert "NONFINITE_SCALAR(loss_sft)" in p_t5.stdout

    # Tamper 6 (#146 Defect #4): Non-zero resume drift (5e-8) MUST fail closed (exact 0 ULP!)
    b_res = tmp_path / "bundle_resume_drift"
    shutil.copytree(bundle_dir, b_res)
    g_res_p = b_res / "expected_outputs" / "parity_golden.json"
    g_res = json.loads(g_res_p.read_text(encoding="utf-8"))
    g_res["within_device_resume_diff"] = 5e-8
    g_res_p.write_text(json.dumps(g_res, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    _reseal(b_res, ("expected_outputs/parity_golden.json",))
    p_t6 = subprocess.run(
        [sys.executable, str(TRANSFER_CLI), "verify", "--bundle", str(b_res), "--allow-cpu"],
        env=_cpu_env(),
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert p_t6.returncode == 3
    assert "ZERO_INVARIANT_FAIL(within_device_resume_diff)" in p_t6.stdout

    # Tamper 7 (#146 Defect #5a): Manifest path traversal ../outside.txt -> exit 3
    b_trav = tmp_path / "bundle_path_traversal"
    shutil.copytree(bundle_dir, b_trav)
    outside = tmp_path / "outside.txt"
    outside.write_text("outside", encoding="utf-8")
    m_trav_p = b_trav / "transfer_manifest.json"
    m_trav = json.loads(m_trav_p.read_text(encoding="utf-8"))
    m_trav["files"]["../outside.txt"] = {"sha256": _h(outside), "bytes": 7}
    m_trav["file_count"] = len(m_trav["files"])
    m_trav_p.write_text(json.dumps(m_trav, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    Path(f"{m_trav_p}.sha256").write_text(f"{_h(m_trav_p)}  {m_trav_p.name}\n", encoding="utf-8")
    p_t7 = subprocess.run(
        [sys.executable, str(TRANSFER_CLI), "verify", "--bundle", str(b_trav), "--allow-cpu"],
        env=_cpu_env(),
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert p_t7.returncode == 3
    assert "MANIFEST_PATH_TRAVERSAL" in p_t7.stdout

    # Tamper 8 (#146 Defect #5b): Empty manifest["files"] = {} -> exit 3
    b_empty = tmp_path / "bundle_empty_manifest"
    shutil.copytree(bundle_dir, b_empty)
    m_emp_p = b_empty / "transfer_manifest.json"
    m_emp = json.loads(m_emp_p.read_text(encoding="utf-8"))
    m_emp["files"] = {}
    m_emp["file_count"] = 0
    m_emp_p.write_text(json.dumps(m_emp, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    Path(f"{m_emp_p}.sha256").write_text(f"{_h(m_emp_p)}  {m_emp_p.name}\n", encoding="utf-8")
    p_t8 = subprocess.run(
        [sys.executable, str(TRANSFER_CLI), "verify", "--bundle", str(b_empty), "--allow-cpu"],
        env=_cpu_env(),
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert p_t8.returncode == 3
    assert "INCOMPLETE_MANIFEST" in p_t8.stdout

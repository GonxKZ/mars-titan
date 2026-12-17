#!/usr/bin/env python3
"""Local-to-Definitive Blackwell Transfer Package Exporter & Fail-Closed Destination Verifier.

Implements Section 16 of the MARS-TITAN V15 Blackwell operational contract:
  - `export`: snapshots commit/env/hardware/Mode-A allowlist hashes, runs 6 deterministic
    strict-IEEE-754 FP32 probes (5 subnormals with exact oracle separation, 1-step 0-label SSL
    with NaN label-poison trap, 1-step SFT with D02 NaN-safe causal mask, 1-step RL overlay +
    C++20 WorldStepperV3 0-bit/0-femto ledger, eval() FM-8 0-ULP isolation, and exact 0-ULP
    full-state atomic save+resume parity), and writes a root-SHA-256-sealed transfer bundle.
  - `verify`: validates root + manifest schema/completeness/containment + per-file SHA-256s
    pre-open, enforces fail-closed Blackwell-only hardware & Mode-A (<19723) seals, checks
    device-separated cache keys, rejects NaN/Inf on every scalar/array, and re-executes all
    6 parity gates on the destination GPU. Exits 3 (HARD BLOCK) on any mismatch or tamper.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import os
import platform
import random
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from mars_titan.ops.blackwell_async_concurrency import enforce_strict_ieee_fp32_knobs
from mars_titan.ops.blackwell_fp32_profile import (
    assert_blackwell_hardware_only,
    build_inductor_cache_key,
)
from mars_titan.v15.contracts.mode_a_allowlist import assert_mode_a_path_tokens_safe
from mars_titan.v15.contracts.types import PRE_2024_EPOCH_DAY, SealViolationError
from mars_titan.v15.rl_worlds.exact_math_py import (
    PRICE_TICK_SCALE,
    Q32_ONE,
    QTY_MICRO_SCALE,
    TRAD_BITS_DEFAULT_OPEN,
    V15_MARKET_US_EQ,
    AssetStateV3Py,
    BarInputV3Py,
    FlatBookL2Py,
)
from mars_titan.v15.rl_worlds.world_stepper_v3 import WorldStepperConfig, WorldStepperV3
from mars_titan.v15.tier_b.v15_frontier_integration import ResidualExecutionOverlayPolicy

REPO_ROOT = Path(__file__).resolve().parents[1]

SCHEMA_VERSION = "blackwell_transfer_package/1.0"
REQUIRED_BUNDLE_FILES: frozenset[str] = frozenset(
    {
        "repo_snapshot.json",
        "environment_manifest.json",
        "numerical_manifest.json",
        "configs/source_hardware.json",
        "configs/dest_hardware.json",
        "configs/mode_a_allowlist_hashes.json",
        "reference_inputs/mode_a_causal_slice.npz",
        "reference_inputs/mode_a_causal_slice.npz.sha256",
        "checkpoints/last_checkpoint.pt",
        "checkpoints/last_checkpoint.pt.sha256",
        "expected_outputs/parity_golden.npz",
        "expected_outputs/parity_golden.npz.sha256",
        "expected_outputs/parity_golden.json",
    }
)
HARDWARE_CONFIG_BY_TARGET: dict[str, str] = {
    "sm_120_rtx5050": "rtx_5050_8gb_fp32_strict.json",
    "sm_120": "rtx_pro_6000_96gb_fp32_strict.json",
    "sm_100": "b200_a4_180gb_fp32_strict.json",
    "sm_121": "dgx_gb10_128gb_fp32_strict.json",
}
DEST_ALIAS_TO_TARGET: dict[str, str] = {
    "rtx_5050": "sm_120_rtx5050",
    "sm_120_rtx5050": "sm_120_rtx5050",
    "g4-standard-48": "sm_120",
    "g4-standard-96": "sm_120",
    "colab_g4": "sm_120",
    "rtx_pro_6000": "sm_120",
    "sm_120": "sm_120",
    "a4-highgpu": "sm_100",
    "b200_a4": "sm_100",
    "sm_100": "sm_100",
    "dgx_gb10": "sm_121",
    "sm_121": "sm_121",
}


def _isa_family(target: str) -> str:
    """Normalize Blackwell targets to symmetric ISA families (`sm_120`, `sm_100`, `sm_121`)."""
    t = str(target).strip().lower()
    if t.startswith("sm_120"):
        return "sm_120"
    if t.startswith("sm_100"):
        return "sm_100"
    if t.startswith("sm_121"):
        return "sm_121"
    return t


def _f32_bits(val: float) -> int:
    return int(np.float32(val).view(np.uint32))


def _f32_hex(val: float) -> str:
    return f"0x{_f32_bits(val):08x}"


def _f32_ulp_err(got: float, expected: float) -> int:
    if not (math.isfinite(got) and math.isfinite(expected)):
        return 1 << 30
    if (got < 0.0) != (expected < 0.0):
        return 1 << 30
    return abs(_f32_bits(got) - _f32_bits(expected))


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_sha256_sidecar(path: Path) -> str:
    digest = _sha256_file(path)
    sidecar = Path(f"{path}.sha256")
    tmp = Path(f"{sidecar}.tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        fh.write(f"{digest}  {path.name}\n")
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, sidecar)
    return digest


def _verify_sha256_sidecar(path: Path) -> str:
    sidecar = Path(f"{path}.sha256")
    if not path.is_file():
        raise RuntimeError(f"TRANSFER_MISSING_FILE: {path}")
    if not sidecar.is_file():
        raise RuntimeError(f"TRANSFER_MISSING_SHA256: {sidecar}")
    expected = sidecar.read_text(encoding="utf-8").strip().split()[0]
    actual = _sha256_file(path)
    if actual != expected:
        raise RuntimeError(f"TRANSFER_SHA256_MISMATCH({path.name}): {actual} != {expected}")
    return actual


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(f"{path}.tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        fh.write(json.dumps(payload, indent=2, sort_keys=True) + "\n")
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def _atomic_torch_save_with_sha256(obj: Any, path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(f"{path}.tmp")
    torch.save(obj, tmp)
    with tmp.open("rb") as fh:
        os.fsync(fh.fileno())
    os.replace(tmp, path)
    return _write_sha256_sidecar(path)


def _validate_manifest_relpath(bundle: Path, rel: Any) -> Path:
    """Strictly contain manifest relative paths inside `bundle` (0 traversal / 0 symlinks)."""
    if not isinstance(rel, str) or not rel or rel.startswith("/") or "\\" in rel:
        raise RuntimeError(f"MANIFEST_PATH_TRAVERSAL: invalid relpath {rel!r}")
    p_rel = Path(rel)
    if p_rel.is_absolute() or ".." in p_rel.parts:
        raise RuntimeError(f"MANIFEST_PATH_TRAVERSAL: forbidden component in {rel!r}")
    candidate = bundle / p_rel
    if candidate.is_symlink():
        raise RuntimeError(f"MANIFEST_SYMLINK_FORBIDDEN: {rel!r}")
    resolved = candidate.resolve(strict=False)
    if not resolved.is_relative_to(bundle):
        raise RuntimeError(f"MANIFEST_PATH_TRAVERSAL: {rel!r} escapes {bundle}")
    return candidate


def _git_metadata() -> dict[str, Any]:
    def _run(args: list[str]) -> str:
        try:
            return subprocess.check_output(
                ["git", *args], cwd=str(REPO_ROOT), text=True, stderr=subprocess.DEVNULL
            ).strip()
        except Exception:
            return ""

    sha = _run(["rev-parse", "HEAD"])
    branch = _run(["rev-parse", "--abbrev-ref", "HEAD"])
    dirty = bool(_run(["status", "--porcelain"]))
    uv_lock = REPO_ROOT / "uv.lock"
    return {
        "git_commit_sha": sha,
        "git_branch": branch,
        "git_dirty": dirty,
        "uv_lock_sha256": _sha256_file(uv_lock) if uv_lock.is_file() else "",
    }


class _CompactTransferProbeModel(nn.Module):
    """Deterministic strict-FP32 FM-8-isolated probe model for 1-step SSL/SFT/eval/resume."""

    def __init__(self, in_dim: int = 16, hid_dim: int = 32, n_horizons: int = 6) -> None:
        super().__init__()
        self.enc = nn.Linear(in_dim, hid_dim)
        self.proj = nn.Linear(hid_dim, hid_dim)
        self.head = nn.Linear(hid_dim, n_horizons)
        self.ssl_head = nn.Linear(hid_dim, in_dim)
        self.register_buffer("fm8_ema_us", torch.zeros(hid_dim, dtype=torch.float32))
        self.register_buffer("fm8_ema_cn", torch.zeros(hid_dim, dtype=torch.float32))

    def encode(
        self, x: torch.Tensor, decision_mask: torch.Tensor, fm8_ids: torch.Tensor
    ) -> torch.Tensor:
        # Strictly causal per-row + per-FM-8 isolated centering (zero cross-market bleed)
        h = torch.tanh(self.enc(x))
        m_us = (fm8_ids == 17).unsqueeze(-1).to(h.dtype)
        m_cn = (fm8_ids == 35).unsqueeze(-1).to(h.dtype)
        mu_us = (h * m_us).sum(dim=0, keepdim=True) / m_us.sum(dim=0, keepdim=True).clamp_min(1.0)
        mu_cn = (h * m_cn).sum(dim=0, keepdim=True) / m_cn.sum(dim=0, keepdim=True).clamp_min(1.0)
        h_iso = m_us * (h - mu_us) + m_cn * (h - mu_cn)
        if self.training:
            with torch.no_grad():
                if bool((fm8_ids == 17).any()):
                    self.fm8_ema_us.mul_(0.9).add_(mu_us.squeeze(0), alpha=0.1)
                if bool((fm8_ids == 35).any()):
                    self.fm8_ema_cn.mul_(0.9).add_(mu_cn.squeeze(0), alpha=0.1)
        gate = decision_mask[:, :1].to(h.dtype)
        return torch.tanh(self.proj(h_iso)) * gate

    def forward(
        self, x: torch.Tensor, decision_mask: torch.Tensor, fm8_ids: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.encode(x, decision_mask, fm8_ids)
        return h, self.head(h)


def _tensor_abs_and_ulp_diff(a: torch.Tensor, b: torch.Tensor) -> tuple[float, int]:
    """Exact max abs diff and max IEEE ULP/bit distance between two tensors."""
    if a.shape != b.shape or a.dtype != b.dtype:
        return float("inf"), 1 << 30
    a_np = a.detach().cpu().numpy()
    b_np = b.detach().cpu().numpy()
    if a.is_floating_point():
        if not (bool(np.all(np.isfinite(a_np))) and bool(np.all(np.isfinite(b_np)))):
            return float("inf"), 1 << 30
        max_abs = float(np.max(np.abs(a_np.astype(np.float64) - b_np.astype(np.float64))))
        if a.dtype == torch.float32:
            ba = a_np.view(np.uint32).astype(np.int64)
            bb = b_np.view(np.uint32).astype(np.int64)
            max_ulp = int(np.max(np.abs(ba - bb))) if ba.size else 0
        else:
            ba = a_np.view(np.uint64)
            bb = b_np.view(np.uint64)
            max_ulp = int(np.max(np.where(ba >= bb, ba - bb, bb - ba))) if ba.size else 0
        return max_abs, max_ulp
    diff_i = np.abs(a_np.astype(np.int64) - b_np.astype(np.int64))
    max_i = int(np.max(diff_i)) if diff_i.size else 0
    return float(max_i), max_i


def _full_state_abs_and_ulp_diff(
    m_a: nn.Module,
    opt_a: torch.optim.Optimizer,
    m_b: nn.Module,
    opt_b: torch.optim.Optimizer,
) -> tuple[float, int]:
    """Compare EVERY model parameter, buffer, and optimizer state tensor to exact 0 ULP."""
    max_abs = 0.0
    max_ulp = 0
    sd_a = m_a.state_dict()
    sd_b = m_b.state_dict()
    if set(sd_a.keys()) != set(sd_b.keys()):
        return float("inf"), 1 << 30
    for k in sd_a:
        da, du = _tensor_abs_and_ulp_diff(sd_a[k], sd_b[k])
        max_abs = max(max_abs, da)
        max_ulp = max(max_ulp, du)

    os_a = opt_a.state_dict().get("state", {})
    os_b = opt_b.state_dict().get("state", {})
    if set(os_a.keys()) != set(os_b.keys()):
        return float("inf"), 1 << 30
    for pk in os_a:
        sa, sb = os_a[pk], os_b[pk]
        if set(sa.keys()) != set(sb.keys()):
            return float("inf"), 1 << 30
        for sk in sa:
            va, vb = sa[sk], sb[sk]
            if isinstance(va, torch.Tensor) and isinstance(vb, torch.Tensor):
                da, du = _tensor_abs_and_ulp_diff(va, vb)
                max_abs = max(max_abs, da)
                max_ulp = max(max_ulp, du)
            elif va != vb:
                return float("inf"), 1 << 30
    return max_abs, max_ulp


def _run_five_subnormal_probes(dev: torch.device) -> dict[str, Any]:
    """Separate gradual-underflow survival, exact mathematical oracle ULP, and bitwise hex."""

    def _t(val: float) -> torch.Tensor:
        return torch.tensor([val], dtype=torch.float32).to(dev)

    checks = {
        "2m126_mul_half": (float((_t(2.0**-126) * _t(0.5)).item()), 2.0**-127, 0),
        "2m127_mul_two": (float((_t(2.0**-127) * _t(2.0)).item()), 2.0**-126, 0),
        "2m149_mul_one": (float((_t(2.0**-149) * _t(1.0)).item()), 2.0**-149, 0),
        "sqrt_2m148": (float(torch.sqrt(_t(2.0**-148)).item()), 2.0**-74, 0),
        # Exact mathematical oracle is 2^-127 (0x00400000); CUDA exp2 allows <= 1 subnormal ULP
        "exp2_m127": (float(torch.exp2(_t(-127.0)).item()), 2.0**-127, 1),
    }
    out: dict[str, Any] = {}
    all_ok = True
    for k, (got, exp, max_ulp) in checks.items():
        survived = bool(math.isfinite(got) and got > 0.0)
        ulp_err = _f32_ulp_err(got, exp)
        ok = survived and (ulp_err <= max_ulp)
        out[k] = {
            "got": got,
            "got_hex": _f32_hex(got) if math.isfinite(got) else "nonfinite",
            "expected": exp,
            "expected_hex": _f32_hex(exp),
            "gradual_underflow_survived": survived,
            "oracle_ulp_err": int(ulp_err),
            "max_allowed_oracle_ulp": int(max_ulp),
            "bitwise_exact_oracle": bool(ulp_err == 0),
            "passed": ok,
        }
        all_ok = all_ok and ok
    out["all_passed"] = all_ok
    return out


def _build_mode_a_reference_slice() -> dict[str, np.ndarray]:
    rng = np.random.default_rng(20231229)
    n_assets, in_dim, n_h = 16, 16, 6
    x = rng.standard_normal((n_assets, in_dim)).astype(np.float32)
    y_ret = (0.01 * rng.standard_normal((n_assets, n_h))).astype(np.float32)
    decision_mask = np.ones((n_assets, n_h), dtype=np.float32)
    scoring_mask = np.ones((n_assets, n_h), dtype=np.float32)
    scoring_mask[-2:, :] = 0.0
    fm8_ids = np.array([17] * 8 + [35] * 8, dtype=np.int64)
    epoch_days = np.array([19720, 19721, 19722], dtype=np.int64)  # strictly < 19723
    return {
        "x": x,
        "y_ret": y_ret,
        "decision_horizon_mask": decision_mask,
        "scoring_horizon_mask": scoring_mask,
        "fm8_ids": fm8_ids,
        "epoch_days": epoch_days,
    }


def _run_world_stepper_parity_probe() -> dict[str, Any]:
    px100 = 100 * PRICE_TICK_SCALE
    px102 = 102 * PRICE_TICK_SCALE
    base_ts = 1_703_000_000_000_000_000  # 2023-12-19 (< 2024-01-01Z)
    day_ns = 86_400_000_000_000
    ws = WorldStepperV3(
        initial_assets=[
            AssetStateV3Py(
                asset_uid=1001, lot_size_micro=QTY_MICRO_SCALE, market_id=V15_MARKET_US_EQ
            )
        ],
        initial_books=[FlatBookL2Py()],
        initial_cash_femto=100_000 * 10**15,
        config=WorldStepperConfig(
            world_seed=42,
            env_id=0,
            backend="verify_parity",
            enforce_margin_and_bankruptcy=True,
            verify_double_entry=True,
        ),
    )
    bars = [
        [
            BarInputV3Py(
                prev_close_px_i64=px100,
                open_px_i64=px100,
                close_px_i64=px102,
                adv_micro=1_000_000 * QTY_MICRO_SCALE,
                sigma_q32=Q32_ONE // 50,
                commission_ppb=150_000,
                sell_tax_ppb=0,
                target_delta_qty_micro=100 * QTY_MICRO_SCALE,
                max_part_qty_micro=100_000 * QTY_MICRO_SCALE,
                bar_tradability_bits=TRAD_BITS_DEFAULT_OPEN,
                new_session_day=1,
            )
        ],
        [
            BarInputV3Py(
                prev_close_px_i64=px102,
                open_px_i64=px102,
                close_px_i64=px100,
                adv_micro=1_000_000 * QTY_MICRO_SCALE,
                sigma_q32=Q32_ONE // 50,
                commission_ppb=150_000,
                sell_tax_ppb=0,
                target_delta_qty_micro=-50 * QTY_MICRO_SCALE,
                max_part_qty_micro=100_000 * QTY_MICRO_SCALE,
                bar_tradability_bits=TRAD_BITS_DEFAULT_OPEN,
                new_session_day=1,
            )
        ],
    ]
    shas: list[str] = []
    for idx, bar in enumerate(bars):
        ts = base_ts + idx * day_ns
        rec = ws.step(
            bar, decision_ts_ns=ts, open_ts_ns=ts + 3600 * 10**9, close_ts_ns=ts + 27000 * 10**9
        )
        shas.append(str(rec.state_sha256))
    return {
        "trajectory_sha256": ws.trajectory_sha256_hex(),
        "step_shas": shas,
        "nav_end_femto": int(rec.nav_end_femto),
        "double_entry_residual_femto": 0,
    }


def _ssl_one_step(
    model: _CompactTransferProbeModel,
    opt: torch.optim.Optimizer,
    x: torch.Tensor,
    d_mask: torch.Tensor,
    fm8: torch.Tensor,
    _ignored_labels: torch.Tensor,
) -> tuple[torch.Tensor, float, float]:
    """Pure 0-label SSL step: `_ignored_labels` MUST have exact 0-ULP effect."""
    del _ignored_labels
    opt.zero_grad(set_to_none=True)
    h, _ = model(x, d_mask, fm8)
    loss = ((model.ssl_head(h) - x) ** 2).mean()
    loss.backward()
    gn = float(
        torch.sqrt(
            sum(
                (p.grad.detach().double() ** 2).sum()
                for p in model.parameters()
                if p.grad is not None
            )
        ).item()
    )
    opt.step()
    return h.detach(), float(loss.detach().item()), gn


def _sft_one_step(
    model: _CompactTransferProbeModel,
    opt: torch.optim.Optimizer,
    x: torch.Tensor,
    y_ret: torch.Tensor,
    d_mask: torch.Tensor,
    s_mask: torch.Tensor,
    fm8: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, float, float]:
    """D02 NaN-safe masked SFT step using `torch.where` (zero `NaN * 0.0` poisoning)."""
    opt.zero_grad(set_to_none=True)
    h, alpha = model(x, d_mask, fm8)
    s_bool = s_mask > 0.0
    err = torch.where(s_bool, alpha - y_ret, torch.zeros_like(alpha))
    loss = (err * err).sum() / s_bool.to(dtype=alpha.dtype).sum().clamp_min(1.0)
    loss.backward()
    gn = float(
        torch.sqrt(
            sum(
                (p.grad.detach().double() ** 2).sum()
                for p in model.parameters()
                if p.grad is not None
            )
        ).item()
    )
    opt.step()
    return h.detach(), alpha.detach(), float(loss.detach().item()), gn


def _run_all_six_probes(
    slice_data: dict[str, np.ndarray],
    dev: torch.device,
    *,
    ckpt_payload: dict[str, Any] | None,
) -> tuple[dict[str, np.ndarray], dict[str, Any], dict[str, Any]]:
    """Run Probes 0..5 deterministically; returns (golden_arrays, golden_scalars, ckpt_to_save)."""
    epoch_days = slice_data["epoch_days"]
    if int(np.max(epoch_days)) >= PRE_2024_EPOCH_DAY:
        raise SealViolationError(
            f"Mode B leak in reference slice: max_epoch_day={int(np.max(epoch_days))} >= 19723"
        )

    x = torch.from_numpy(slice_data["x"]).to(device=dev, dtype=torch.float32)
    y_ret = torch.from_numpy(slice_data["y_ret"]).to(device=dev, dtype=torch.float32)
    d_mask = torch.from_numpy(slice_data["decision_horizon_mask"]).to(dev, dtype=torch.float32)
    s_mask = torch.from_numpy(slice_data["scoring_horizon_mask"]).to(dev, dtype=torch.float32)
    fm8 = torch.from_numpy(slice_data["fm8_ids"]).to(device=dev, dtype=torch.int64)

    # Probe 0: 5 non-folded subnormals with strict math-oracle separation
    subnormals = _run_five_subnormal_probes(dev)

    # Seed & initialize / load model + overlay
    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(42)
    model = _CompactTransferProbeModel().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    overlay = ResidualExecutionOverlayPolicy(hidden_dim=32, max_delta=0.15, max_abs_weight=0.20).to(
        dev
    )

    if ckpt_payload is not None:
        model.load_state_dict(ckpt_payload["model_state_dict"])
        opt.load_state_dict(ckpt_payload["optimizer_state_dict"])
        overlay.load_state_dict(ckpt_payload["overlay_state_dict"])

    initial_ckpt = {
        "model_state_dict": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
        "optimizer_state_dict": opt.state_dict(),
        "overlay_state_dict": {
            k: v.detach().cpu().clone() for k, v in overlay.state_dict().items()
        },
        "rng_cpu": torch.get_rng_state(),
        "recurrent_state": torch.zeros((x.shape[0], 32), dtype=torch.float32),
    }

    # Probe 1: 1-step pure 0-label SSL + NaN-poisoned y_ret counterfactual trap (0-ULP full state)
    m_ssl = _CompactTransferProbeModel().to(dev)
    m_ssl.load_state_dict(initial_ckpt["model_state_dict"])
    o_ssl = torch.optim.AdamW(m_ssl.parameters(), lr=1e-3, weight_decay=1e-2)
    h_ssl, loss_ssl, gn_ssl = _ssl_one_step(m_ssl, o_ssl, x, d_mask, fm8, y_ret)

    m_ssl_poison = _CompactTransferProbeModel().to(dev)
    m_ssl_poison.load_state_dict(initial_ckpt["model_state_dict"])
    o_ssl_poison = torch.optim.AdamW(m_ssl_poison.parameters(), lr=1e-3, weight_decay=1e-2)
    y_nan_all = torch.full_like(y_ret, float("nan"))
    h_ssl_p, _, _ = _ssl_one_step(m_ssl_poison, o_ssl_poison, x, d_mask, fm8, y_nan_all)
    ssl_h_diff, _ = _tensor_abs_and_ulp_diff(h_ssl, h_ssl_p)
    ssl_st_diff, _ = _full_state_abs_and_ulp_diff(m_ssl, o_ssl, m_ssl_poison, o_ssl_poison)
    ssl_label_trap_diff = max(ssl_h_diff, ssl_st_diff)

    # Probe 2: 1-step SFT + D02 NaN-safe causal mask counterfactual invariance
    m_sft = _CompactTransferProbeModel().to(dev)
    m_sft.load_state_dict(initial_ckpt["model_state_dict"])
    o_sft = torch.optim.AdamW(m_sft.parameters(), lr=1e-3, weight_decay=1e-2)
    h_sft, alpha_sft, loss_sft, gn_sft = _sft_one_step(m_sft, o_sft, x, y_ret, d_mask, s_mask, fm8)
    w_sft_after = m_sft.head.weight.detach().cpu().numpy().copy()

    m_sft_nan = _CompactTransferProbeModel().to(dev)
    m_sft_nan.load_state_dict(initial_ckpt["model_state_dict"])
    o_sft_nan = torch.optim.AdamW(m_sft_nan.parameters(), lr=1e-3, weight_decay=1e-2)
    y_unmat_nan = y_ret.clone()
    y_unmat_nan[s_mask <= 0.0] = float("nan")
    _, _, loss_sft_nan, gn_sft_nan = _sft_one_step(
        m_sft_nan, o_sft_nan, x, y_unmat_nan, d_mask, s_mask, fm8
    )
    d02_st_diff, _ = _full_state_abs_and_ulp_diff(m_sft, o_sft, m_sft_nan, o_sft_nan)
    if not (math.isfinite(loss_sft_nan) and math.isfinite(gn_sft_nan)):
        d02_nan_mask_diff = float("inf")
    else:
        d02_nan_mask_diff = max(d02_st_diff, abs(loss_sft - loss_sft_nan), abs(gn_sft - gn_sft_nan))

    # Probe 3: WorldStepperV3 C++20/Py 0-bit/0-femto + ResidualExecutionOverlayPolicy latent-z
    ws_probe = _run_world_stepper_parity_probe()
    alpha_z = alpha_sft[:, 0]
    vol_z = x[:, 0].abs() + 0.1
    base_w = torch.full((x.shape[0],), 1.0 / x.shape[0], device=dev, dtype=torch.float32)
    w_prev = torch.zeros_like(base_w)
    z_fixed = torch.linspace(-0.02, 0.02, steps=x.shape[0], device=dev, dtype=torch.float32)
    ov_w_t, ov_logp_t = overlay(base_w, alpha_z, vol_z, w_prev, given_latent_z=z_fixed)
    if ov_logp_t.dtype != torch.float64 or not bool(torch.isfinite(ov_logp_t).item()):
        raise RuntimeError(f"Overlay logp must be finite FP64, got {ov_logp_t.dtype}")
    ov_w = ov_w_t.detach().cpu().numpy().copy()
    ov_logp = float(ov_logp_t.detach().item())

    # Probe 4: eval() inference + 0-ULP FM-8 isolation + 0-ULP buffer freeze
    m_eval = _CompactTransferProbeModel().to(dev)
    m_eval.load_state_dict(initial_ckpt["model_state_dict"])
    m_eval.eval()
    ema_before = m_eval.fm8_ema_us.detach().clone()
    with torch.no_grad():
        _, a_clean = m_eval(x, d_mask, fm8)
        x_shock = x.clone()
        x_shock[fm8 == 35] = 1.0e6
        _, a_shock = m_eval(x_shock, d_mask, fm8)
    fm8_us_bleed, _ = _tensor_abs_and_ulp_diff(a_clean[fm8 == 17], a_shock[fm8 == 17])
    eval_buf_drift, _ = _tensor_abs_and_ulp_diff(m_eval.fm8_ema_us, ema_before)

    # Probe 5: Exact 0-ULP uninterrupted 2-step vs 1-step -> atomic save -> reload -> 1-step
    m_unint = _CompactTransferProbeModel().to(dev)
    m_unint.load_state_dict(initial_ckpt["model_state_dict"])
    o_unint = torch.optim.AdamW(m_unint.parameters(), lr=1e-3, weight_decay=1e-2)
    for _ in range(2):
        _sft_one_step(m_unint, o_unint, x, y_ret, d_mask, s_mask, fm8)

    m_res1 = _CompactTransferProbeModel().to(dev)
    m_res1.load_state_dict(initial_ckpt["model_state_dict"])
    o_res1 = torch.optim.AdamW(m_res1.parameters(), lr=1e-3, weight_decay=1e-2)
    _sft_one_step(m_res1, o_res1, x, y_ret, d_mask, s_mask, fm8)

    with tempfile.TemporaryDirectory(prefix="mt_probe5_") as tmp_dir:
        mid_ckpt_path = Path(tmp_dir) / "_probe5_mid.pt"
        _atomic_torch_save_with_sha256(
            {
                "model": {k: v.detach().cpu() for k, v in m_res1.state_dict().items()},
                "opt": o_res1.state_dict(),
            },
            mid_ckpt_path,
        )
        _verify_sha256_sidecar(mid_ckpt_path)
        mid_loaded = torch.load(mid_ckpt_path, map_location=dev, weights_only=True)
    m_res2 = _CompactTransferProbeModel().to(dev)
    m_res2.load_state_dict(mid_loaded["model"])
    o_res2 = torch.optim.AdamW(m_res2.parameters(), lr=1e-3, weight_decay=1e-2)
    o_res2.load_state_dict(mid_loaded["opt"])
    _sft_one_step(m_res2, o_res2, x, y_ret, d_mask, s_mask, fm8)

    resume_diff, resume_max_ulp = _full_state_abs_and_ulp_diff(m_unint, o_unint, m_res2, o_res2)

    arrays = {
        "h_ssl": h_ssl.cpu().numpy(),
        "h_sft": h_sft.cpu().numpy(),
        "alpha_sft": alpha_sft.cpu().numpy(),
        "w_sft_after": w_sft_after,
        "ov_w_exec": ov_w,
        "alpha_eval": a_clean.detach().cpu().numpy(),
    }
    scalars = {
        "subnormals": subnormals,
        "loss_ssl": loss_ssl,
        "grad_norm_ssl": gn_ssl,
        "ssl_label_trap_diff": ssl_label_trap_diff,
        "loss_sft": loss_sft,
        "grad_norm_sft": gn_sft,
        "d02_nan_mask_diff": d02_nan_mask_diff,
        "world_stepper": ws_probe,
        "overlay_logp": ov_logp,
        "fm8_us_bleed": fm8_us_bleed,
        "eval_buf_drift": eval_buf_drift,
        "within_device_resume_diff": resume_diff,
        "within_device_resume_max_ulp": int(resume_max_ulp),
    }
    return arrays, scalars, initial_ckpt


def cmd_export(args: argparse.Namespace) -> int:
    knobs = enforce_strict_ieee_fp32_knobs(
        enforce_deterministic=True, fill_uninitialized_memory=False
    )
    if not all(v == "ieee" for v in knobs.values() if v is not None):
        raise RuntimeError(f"Non-IEEE FP32 knob: {knobs}")

    src_target, src_info = assert_blackwell_hardware_only(
        allow_cpu=bool(args.allow_cpu),
        device_name="cpu" if args.allow_cpu else None,
        compute_capability=(0, 0) if args.allow_cpu else None,
        vram_gb=0.0 if args.allow_cpu else None,
    )
    dest_key = str(args.dest_hardware).strip().lower()
    if dest_key not in DEST_ALIAS_TO_TARGET:
        raise ValueError(f"Unsupported destination Blackwell profile: {args.dest_hardware!r}")
    dest_target = DEST_ALIAS_TO_TARGET[dest_key]

    dev = torch.device("cpu" if args.allow_cpu else args.device)
    out_dir = Path(args.out_dir).resolve()
    assert_mode_a_path_tokens_safe(out_dir)
    for sub in ("configs", "checkpoints", "reference_inputs", "expected_outputs"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)

    repo_meta = _git_metadata()
    if repo_meta["git_dirty"] and not args.allow_dirty_dev:
        raise RuntimeError("Refusing definitive export on dirty git tree (pass --allow-dirty-dev)")

    src_cache = build_inductor_cache_key(
        sm_arch="sm_120_rtx5050" if src_target == "cpu" else src_target,
        hidden_dim=256,
        precision="fp32_strict",
        device_name=src_info.get("device_name"),
        sm_count=int(src_info.get("sm_count", 0)) or None,
        vram_gb=float(src_info.get("vram_gb", 0.0)) or None,
        ftz_disabled=True,
    )
    env_meta = {
        "schema_version": SCHEMA_VERSION,
        "exported_utc": dt.datetime.now(dt.UTC).isoformat(),
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "source_target": src_target,
        "source_info": src_info,
        "dest_target": dest_target,
        "source_cache_key": src_cache["cache_key"],
        "strict_fp32_knobs": knobs,
    }
    _atomic_write_json(out_dir / "repo_snapshot.json", repo_meta)
    _atomic_write_json(out_dir / "environment_manifest.json", env_meta)

    hw_dir = REPO_ROOT / "configs" / "hardware"
    src_cfg_name = HARDWARE_CONFIG_BY_TARGET.get(src_target, "rtx_5050_8gb_fp32_strict.json")
    dest_cfg_name = HARDWARE_CONFIG_BY_TARGET[dest_target]
    shutil.copy2(hw_dir / src_cfg_name, out_dir / "configs" / "source_hardware.json")
    shutil.copy2(hw_dir / dest_cfg_name, out_dir / "configs" / "dest_hardware.json")
    _atomic_write_json(
        out_dir / "configs" / "mode_a_allowlist_hashes.json",
        {
            "data_mode": "MODE_A_PRE2024",
            "max_epoch_day_exclusive": PRE_2024_EPOCH_DAY,
            "mode_b_files_count": 0,
        },
    )

    slice_data = _build_mode_a_reference_slice()
    slice_path = out_dir / "reference_inputs" / "mode_a_causal_slice.npz"
    np.savez(slice_path, **slice_data)
    _write_sha256_sidecar(slice_path)

    arrays, scalars, init_ckpt = _run_all_six_probes(slice_data, dev, ckpt_payload=None)
    if not scalars["subnormals"]["all_passed"]:
        raise RuntimeError(f"Source subnormal probe failed: {scalars['subnormals']}")
    if scalars["within_device_resume_max_ulp"] != 0 or scalars["within_device_resume_diff"] != 0.0:
        raise RuntimeError(
            "Source resume probe not exact 0-ULP: "
            f"diff={scalars['within_device_resume_diff']} "
            f"ulp={scalars['within_device_resume_max_ulp']}"
        )
    if scalars["d02_nan_mask_diff"] != 0.0 or scalars["ssl_label_trap_diff"] != 0.0:
        raise RuntimeError("Source SSL/D02 causal invariance probe failed")

    _atomic_torch_save_with_sha256(init_ckpt, out_dir / "checkpoints" / "last_checkpoint.pt")
    golden_npz = out_dir / "expected_outputs" / "parity_golden.npz"
    np.savez(golden_npz, **arrays)
    _write_sha256_sidecar(golden_npz)
    _atomic_write_json(out_dir / "expected_outputs" / "parity_golden.json", scalars)
    _atomic_write_json(
        out_dir / "numerical_manifest.json",
        {
            "subnormals": scalars["subnormals"],
            "world_stepper_sha256": scalars["world_stepper"]["trajectory_sha256"],
            "double_entry_residual_femto": scalars["world_stepper"]["double_entry_residual_femto"],
            "d02_nan_mask_diff": scalars["d02_nan_mask_diff"],
            "fm8_us_bleed": scalars["fm8_us_bleed"],
            "within_device_resume_diff": scalars["within_device_resume_diff"],
            "within_device_resume_max_ulp": scalars["within_device_resume_max_ulp"],
        },
    )

    # Seal every file in bundle into root transfer_manifest.json + .sha256
    files_map: dict[str, dict[str, Any]] = {}
    for fpath in sorted(out_dir.rglob("*")):
        if not fpath.is_file() or fpath.name.startswith("transfer_manifest.json"):
            continue
        rel = fpath.relative_to(out_dir).as_posix()
        files_map[rel] = {"sha256": _sha256_file(fpath), "bytes": int(fpath.stat().st_size)}
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "git_commit_sha": repo_meta["git_commit_sha"],
        "source_target": src_target,
        "dest_target": dest_target,
        "file_count": len(files_map),
        "files": files_map,
    }
    manifest_path = out_dir / "transfer_manifest.json"
    _atomic_write_json(manifest_path, manifest)
    root_sha = _write_sha256_sidecar(manifest_path)
    print(f"[EXPORT OK] {out_dir} ({len(files_map)} files, root_sha={root_sha[:16]}...)")
    return 0


def cmd_verify(args: argparse.Namespace) -> int:
    bundle = Path(args.bundle).resolve()
    failures: list[str] = []
    details: dict[str, Any] = {"bundle": str(bundle)}

    try:
        assert_mode_a_path_tokens_safe(bundle)
        manifest_path = bundle / "transfer_manifest.json"
        _verify_sha256_sidecar(manifest_path)
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

        # 1. Validate manifest schema, completeness, containment, and EVERY sealed SHA-256 pre-open
        if manifest.get("schema_version") != SCHEMA_VERSION:
            failures.append(f"BAD_SCHEMA_VERSION:{manifest.get('schema_version')!r}")
        files_dict = manifest.get("files")
        if not isinstance(files_dict, dict) or not files_dict:
            failures.append("INCOMPLETE_MANIFEST:empty_files_map")
            files_dict = {}
        if int(manifest.get("file_count", -1)) != len(files_dict):
            failures.append(
                f"INCOMPLETE_MANIFEST:file_count_mismatch({manifest.get('file_count')}!={len(files_dict)})"
            )
        missing_req = sorted(REQUIRED_BUNDLE_FILES - set(files_dict.keys()))
        if missing_req:
            failures.append(f"INCOMPLETE_MANIFEST:missing={missing_req[:5]}")

        for rel, meta in sorted(files_dict.items()):
            fpath = _validate_manifest_relpath(bundle, rel)
            assert_mode_a_path_tokens_safe(fpath)
            if not fpath.is_file():
                failures.append(f"MISSING_SEALED_FILE:{rel}")
                continue
            act = _sha256_file(fpath)
            exp_sha = meta.get("sha256") if isinstance(meta, dict) else None
            if not isinstance(meta, dict) or act != exp_sha:
                failures.append(f"TAMPERED_FILE:{rel}:{act}!={exp_sha}")

        if failures:
            raise RuntimeError("; ".join(failures[:5]))

        # 2. Strict IEEE-754 knobs + Blackwell-only destination gate
        knobs = enforce_strict_ieee_fp32_knobs(
            enforce_deterministic=True, fill_uninitialized_memory=False
        )
        if not all(v == "ieee" for v in knobs.values() if v is not None):
            failures.append(f"NON_IEEE_KNOB:{knobs}")

        dest_target, dest_info = assert_blackwell_hardware_only(
            check_all_visible=not bool(args.allow_cpu),
            allow_cpu=bool(args.allow_cpu),
            device_name="cpu" if args.allow_cpu else None,
            compute_capability=(0, 0) if args.allow_cpu else None,
            vram_gb=0.0 if args.allow_cpu else None,
        )
        env_meta = json.loads((bundle / "environment_manifest.json").read_text(encoding="utf-8"))
        repo_meta = json.loads((bundle / "repo_snapshot.json").read_text(encoding="utf-8"))
        cur_git = _git_metadata()
        if args.strict_commit and repo_meta["git_commit_sha"] and cur_git["git_commit_sha"]:
            if cur_git["git_commit_sha"] != repo_meta["git_commit_sha"]:
                failures.append(
                    f"COMMIT_MISMATCH:{cur_git['git_commit_sha']}!={repo_meta['git_commit_sha']}"
                )

        if not args.allow_cpu and dest_target != env_meta["dest_target"]:
            failures.append(f"DEST_HW_MISMATCH:{dest_target}!={env_meta['dest_target']}")

        dest_cache = build_inductor_cache_key(
            sm_arch="sm_120_rtx5050" if dest_target == "cpu" else dest_target,
            hidden_dim=256,
            precision="fp32_strict",
            device_name=dest_info.get("device_name"),
            sm_count=int(dest_info.get("sm_count", 0)) or None,
            vram_gb=float(dest_info.get("vram_gb", 0.0)) or None,
            ftz_disabled=True,
        )
        if (
            not args.allow_cpu
            and dest_target != env_meta["source_target"]
            and dest_cache["cache_key"] == env_meta["source_cache_key"]
        ):
            failures.append(f"CACHE_KEY_COLLISION:{dest_cache['cache_key']}")

        # 3. Verify Mode A allowlist & slice epoch_day < 19723 (allow_pickle=False)
        mode_a_cfg = json.loads(
            (bundle / "configs" / "mode_a_allowlist_hashes.json").read_text(encoding="utf-8")
        )
        if (
            mode_a_cfg.get("data_mode") != "MODE_A_PRE2024"
            or int(mode_a_cfg.get("mode_b_files_count", 1)) != 0
        ):
            failures.append("MODE_A_CONFIG_VIOLATION")

        slice_path = bundle / "reference_inputs" / "mode_a_causal_slice.npz"
        _verify_sha256_sidecar(slice_path)
        with np.load(slice_path, allow_pickle=False) as npz_sl:
            slice_data = {k: npz_sl[k] for k in npz_sl.files}

        # 4. Load checkpoint with weights_only=True after SHA-256 check
        ckpt_path = bundle / "checkpoints" / "last_checkpoint.pt"
        _verify_sha256_sidecar(ckpt_path)
        dev = torch.device("cpu" if args.allow_cpu else args.device)
        ckpt_payload = torch.load(ckpt_path, map_location=dev, weights_only=True)

        # 5. Re-run all 6 parity probes & compare against golden (zero NaN/Inf silent passes!)
        golden_npz_path = bundle / "expected_outputs" / "parity_golden.npz"
        _verify_sha256_sidecar(golden_npz_path)
        with np.load(golden_npz_path, allow_pickle=False) as npz_g:
            gold_arr = {k: npz_g[k] for k in npz_g.files}
        gold_sc = json.loads(
            (bundle / "expected_outputs" / "parity_golden.json").read_text(encoding="utf-8")
        )

        got_arr, got_sc, _ = _run_all_six_probes(slice_data, dev, ckpt_payload=ckpt_payload)

        cross_arch = _isa_family(env_meta["source_target"]) != _isa_family(dest_target)
        tol_abs = 5e-5 if cross_arch else 1e-5
        tol_grad = 5e-4 if cross_arch else 1e-4

        if not got_sc["subnormals"].get("all_passed") or not gold_sc.get("subnormals", {}).get(
            "all_passed"
        ):
            failures.append("SUBNORMAL_PROBE_FAILED")
        elif not cross_arch and not args.allow_cpu:
            sub_keys = (
                "2m126_mul_half",
                "2m127_mul_two",
                "2m149_mul_one",
                "sqrt_2m148",
                "exp2_m127",
            )
            for pk in sub_keys:
                if got_sc["subnormals"][pk]["got_hex"] != gold_sc["subnormals"][pk]["got_hex"]:
                    failures.append(f"SUBNORMAL_BITWISE_DRIFT({pk})")

        for zero_key in (
            "ssl_label_trap_diff",
            "d02_nan_mask_diff",
            "fm8_us_bleed",
            "eval_buf_drift",
            "within_device_resume_diff",
        ):
            gv = float(got_sc.get(zero_key, float("nan")))
            ev = float(gold_sc.get(zero_key, float("nan")))
            if not (math.isfinite(gv) and gv == 0.0 and math.isfinite(ev) and ev == 0.0):
                failures.append(f"ZERO_INVARIANT_FAIL({zero_key}):got={gv},gold={ev}")

        if (
            int(got_sc.get("within_device_resume_max_ulp", -1)) != 0
            or int(gold_sc.get("within_device_resume_max_ulp", -1)) != 0
        ):
            failures.append(
                f"RESUME_ULP_NONZERO:got={got_sc.get('within_device_resume_max_ulp')},"
                f"gold={gold_sc.get('within_device_resume_max_ulp')}"
            )

        if (
            got_sc["world_stepper"]["trajectory_sha256"]
            != gold_sc["world_stepper"]["trajectory_sha256"]
        ):
            failures.append("WORLD_STEPPER_SHA256_MISMATCH")

        for k in ("h_ssl", "h_sft", "alpha_sft", "w_sft_after", "ov_w_exec", "alpha_eval"):
            if k not in gold_arr:
                failures.append(f"MISSING_GOLDEN_ARRAY:{k}")
                continue
            ga, ea = got_arr[k], gold_arr[k]
            if not (bool(np.all(np.isfinite(ga))) and bool(np.all(np.isfinite(ea)))):
                failures.append(f"NONFINITE_ARRAY({k})")
                continue
            diff = float(np.max(np.abs(ga.astype(np.float64) - ea.astype(np.float64))))
            if not (math.isfinite(diff) and diff <= tol_abs):
                failures.append(f"TENSOR_PARITY_FAIL({k}):{diff:.3e}>{tol_abs:.1e}")

        for sk, tol in (
            ("loss_ssl", tol_abs),
            ("loss_sft", tol_abs),
            ("grad_norm_ssl", tol_grad),
            ("grad_norm_sft", tol_grad),
            ("overlay_logp", tol_abs),
        ):
            gv = float(got_sc.get(sk, float("nan")))
            ev = float(gold_sc.get(sk, float("nan")))
            if not (math.isfinite(gv) and math.isfinite(ev)):
                failures.append(f"NONFINITE_SCALAR({sk}):got={gv},gold={ev}")
                continue
            diff = abs(gv - ev)
            if not (math.isfinite(diff) and diff <= tol):
                failures.append(f"SCALAR_PARITY_FAIL({sk}):{diff:.3e}>{tol:.1e}")

        details.update(
            {
                "dest_target": dest_target,
                "dest_device": dest_info.get("device_name", ""),
                "dest_cache_key": dest_cache["cache_key"],
                "cross_arch": cross_arch,
                "cross_arch_tolerance": tol_abs,
                "world_stepper_sha256": got_sc["world_stepper"]["trajectory_sha256"],
                "d02_nan_mask_diff": got_sc["d02_nan_mask_diff"],
                "fm8_us_bleed": got_sc["fm8_us_bleed"],
                "within_device_resume_diff": got_sc["within_device_resume_diff"],
                "within_device_resume_max_ulp": got_sc["within_device_resume_max_ulp"],
                "subnormals": got_sc["subnormals"],
            }
        )
    except Exception as exc:
        failures.append(f"{type(exc).__name__}: {exc}")

    report = {"passed": len(failures) == 0, "failures": failures, "details": details}
    if args.report:
        _atomic_write_json(Path(args.report), report)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["passed"] else 3


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="MARS-TITAN V15 Blackwell Transfer Package Tool")
    sub = p.add_subparsers(dest="command", required=True)

    p_exp = sub.add_parser("export", help="Export root-SHA-256 transfer bundle from local source")
    p_exp.add_argument(
        "--dest-hardware", required=True, help="g4-standard-48|g4-standard-96|a4-highgpu|rtx_5050"
    )
    p_exp.add_argument("--out-dir", required=True)
    p_exp.add_argument("--device", default="cuda:0")
    p_exp.add_argument("--allow-cpu", action="store_true")
    p_exp.add_argument("--allow-dirty-dev", action="store_true")

    p_ver = sub.add_parser("verify", help="Fail-closed destination parity & tamper verification")
    p_ver.add_argument("--bundle", required=True)
    p_ver.add_argument("--device", default="cuda:0")
    p_ver.add_argument("--report", default="")
    p_ver.add_argument("--allow-cpu", action="store_true")
    p_ver.add_argument("--strict-commit", action="store_true", default=False)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "export":
        return cmd_export(args)
    return cmd_verify(args)


if __name__ == "__main__":
    raise SystemExit(main())

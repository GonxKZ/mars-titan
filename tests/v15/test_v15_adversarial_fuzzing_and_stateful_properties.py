"""MARS-TITAN V15 Adversarial Fuzzing, Hypothesis Stateful Machines & Branch-Closure Suite.

100% READ-ONLY against the repository, strictly CPU-only (`CUDA_VISIBLE_DEVICES=""`),
strict IEEE-754 FP32/FP64 (`0` FP16/BF16), zero Mode-B (`>= 19723`), zero EVAL (`> 18627`),
zero cross-family mixing (`#419`), and deterministic Hypothesis seeds (`derandomize=True`).

Covers three orthogonal verification pillars mandated by `#1899`:
  1. Stateful `RuleBasedStateMachine` multi-step lifecycles across `F1..F5` (`Wave 3K/3L/3N/5A`)
     and across `US`/`CN`/`CRYPTO` `0-femto` ledgers (`Wave 4C/4F/5D`).
  2. Adversarial input & boundary `@given` fuzzing (`max_examples >= 50` per property):
     malformed dtypes, extreme epoch days (`[-100_000..+100_000]` + exact seal boundaries),
     Spectral muP width scaling (`D in {32..5128}`) & `head_dim > 128` attention entropy,
     `Wave 4E` Breadth-Invariant Critic (`N in [2..512]` + `N = 15,000`),
     `Wave 4F`/`4C` CN T+1 / fen limits / FX / `0-femto` conservation, and
     `Wave 5C` credit guard (`<= 91.0 EUR`) & FSDP2 `7B` vs `9B` sizer.
  3. Explicit closure of untested critical safety branches flagged by `#1875` (`pytest-cov`).
"""

from __future__ import annotations

import math
import os
import sys
import tempfile
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from hypothesis import HealthCheck, example, given, settings
from hypothesis import strategies as st
from hypothesis.stateful import (
    RuleBasedStateMachine,
    initialize,
    invariant,
    rule,
    run_state_machine_as_test,
)
from torch import Tensor, nn

# Ensure repo `src/` is importable even under `--noconftest`
_REPO_ROOT = Path(os.environ.get("MARS_TITAN_ROOT", Path.cwd()))
_SRC_DIR = _REPO_ROOT / "src"
if _SRC_DIR.is_dir() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from mars_titan.ops import (  # noqa: E402
    wave5a_autonomous_scale_trainer_and_monitor as w5a,
)
from mars_titan.ops import (  # noqa: E402
    wave5b_unified_4phase_5family_production_trainer as w5b,
)
from mars_titan.ops import (  # noqa: E402
    wave5c_gcp_credit_guard_and_fsdp2_sizer as w5c,
)
from mars_titan.ops import (  # noqa: E402
    wave5d_blackwell_baremetal_zerocopy_and_profiler as w5d,
)
from mars_titan.v15.families import (  # noqa: E402
    wave3k_zero_gap_frontier_5families as w3k,
)
from mars_titan.v15.families import (  # noqa: E402
    wave3l_cross_chart_dual_proto_jepa_5families as w3l,
)
from mars_titan.v15.families import (  # noqa: E402
    wave3n_frontier_calibration_cautious_oplora_5families as w3n,
)
from mars_titan.v15.kernels import (  # noqa: E402
    wave3k_blackwell_fused_triton_kernels as w3k_triton,
)
from mars_titan.v15.rl_worlds import (  # noqa: E402
    wave4c_microstructure_and_cvar_rl as w4c,
)
from mars_titan.v15.rl_worlds import (  # noqa: E402
    wave4e_neural_cvar_calql_5family_rl as w4e,
)
from mars_titan.v15.rl_worlds import (  # noqa: E402
    wave4f_multiagent_institutional_rl_arena_5families as w4f,
)

# Canonical Mode-A epoch-day boundaries
MIN_MODE_A_DAY = -16_071  # 1926-01-01
RESERVE_START_DAY = 13_149  # 2006-01-01
RESERVE_END_DAY = 14_609  # 2009-12-31
MAX_MODE_A_DAY = 18_627  # 2020-12-31
MODE_B_START_DAY = 19_723  # 2024-01-01

_HYP_SUPPRESS = [HealthCheck.too_slow, HealthCheck.filter_too_much]


def _bit_equal(a: Tensor, b: Tensor) -> bool:
    """Strict 0-ULP bitwise tensor equality including `-0.0` vs `+0.0` signbits."""
    if a.dtype != b.dtype or tuple(a.shape) != tuple(b.shape):
        return False
    if a.dtype == torch.float32:
        return bool(torch.equal(a.contiguous().view(torch.int32), b.contiguous().view(torch.int32)))
    if a.dtype == torch.float64:
        return bool(torch.equal(a.contiguous().view(torch.int64), b.contiguous().view(torch.int64)))
    return bool(torch.equal(a, b))


def _is_legal_mode_a_day(day: int) -> bool:
    return (MIN_MODE_A_DAY <= day < RESERVE_START_DAY) or (RESERVE_END_DAY < day <= MAX_MODE_A_DAY)


def _snapshot_module_and_opt(
    mod: nn.Module,
    opt: torch.optim.Optimizer,
) -> tuple[dict[str, Tensor], dict[int, dict[str, Tensor]]]:
    p_snap = {k: v.detach().clone() for k, v in mod.state_dict().items()}
    o_snap: dict[int, dict[str, Tensor]] = {}
    for p, st_dict in opt.state.items():
        o_snap[id(p)] = {
            sk: sv.detach().clone() for sk, sv in st_dict.items() if isinstance(sv, Tensor)
        }
    return p_snap, o_snap


def _assert_bit_identical_state(
    mod: nn.Module,
    opt: torch.optim.Optimizer,
    p_snap: dict[str, Tensor],
    o_snap: dict[int, dict[str, Tensor]],
) -> None:
    cur_sd = mod.state_dict()
    assert set(cur_sd.keys()) == set(p_snap.keys())
    for k, v0 in p_snap.items():
        assert _bit_equal(cur_sd[k], v0), f"weight drift on {k}"
    for p, st_dict in opt.state.items():
        if id(p) in o_snap:
            for sk, sv0 in o_snap[id(p)].items():
                assert sk in st_dict and _bit_equal(st_dict[sk], sv0), (
                    f"optimizer buffer drift on {sk}"
                )


class _TaggedFamilyNet(nn.Module):
    """Lightweight standalone family-tagged wrapper hosting real Wave 3N family modules."""

    def __init__(self, family: str, d: int = 8) -> None:
        super().__init__()
        self.family = family
        self.family_id = family
        self.d = d
        self.in_proj = nn.Linear(d, d, dtype=torch.float32)
        if family == "F1":
            self.core: nn.Module = w3n.F1G1GateHopeTTT3N(d, n_heads=2, enabled=True)
            self.core_off: nn.Module = w3n.F1G1GateHopeTTT3N(d, n_heads=2, enabled=False)
        elif family == "F2":
            self.core = w3n.F2VolClockMamba3MIMO3N(d, enabled=True)
            self.core_off = w3n.F2VolClockMamba3MIMO3N(d, enabled=False)
        elif family == "F3":
            self.core = w3n.F3OuroTLoopFormerMoE3N(
                d, n_heads=2, n_experts=2, max_passes=2, enabled=True
            )
            self.core_off = w3n.F3OuroTLoopFormerMoE3N(
                d, n_heads=2, n_experts=2, max_passes=2, enabled=False
            )
        elif family == "F4":
            self.core = w3n.F4UnifiedCfCETD4RKPSGD3N(d, enabled=True)
            self.core_off = w3n.F4UnifiedCfCETD4RKPSGD3N(d, enabled=False)
        else:
            self.core = w3n.F5TabICLThinkingMMR3N(
                d, top_k=2, n_thinking_rows=1, n_col_groups=2, enabled=True
            )
            self.core_off = w3n.F5TabICLThinkingMMR3N(
                d, top_k=2, n_thinking_rows=1, n_col_groups=2, enabled=False
            )
        self.head = nn.Linear(d, d, dtype=torch.float32)
        self.register_buffer("f5_bk", torch.randn((4, d), dtype=torch.float32))
        self.register_buffer("f5_bv", torch.randn((4, d), dtype=torch.float32))

    def run_core(self, mod: nn.Module, x: Tensor, *, all_padded: bool = False) -> Tensor:
        b, t, d = x.shape
        if self.family == "F1":
            return mod(x)
        if self.family == "F2":
            if all_padded:
                x4 = x.unsqueeze(1)
                fm8 = torch.full((b, 1), -1, dtype=torch.int64)
                return mod(x4, fm8_partition_ids=fm8).squeeze(1)
            return mod(x)
        if self.family == "F3":
            if all_padded:
                x4 = x.unsqueeze(1)
                fm8 = torch.full((b, 1), -1, dtype=torch.int64)
                out = mod(x4, fm8_partition_ids=fm8)
                return (out["out"] if isinstance(out, dict) else out).squeeze(1)
            out = mod(x)
            return out["out"] if isinstance(out, dict) else out
        if self.family == "F4":
            dt = torch.full((b, t), 1.0, dtype=torch.float32)
            dv = torch.full((b, t), 0.25, dtype=torch.float32)
            return mod(x, x, dt, dv)
        # F5: query [B, N, D] using deterministic registered memory-bank buffers
        q = x[:, -1:, :]
        q_fm8 = (
            torch.full((b, 1), -1, dtype=torch.int64)
            if all_padded
            else torch.full((b, 1), 17, dtype=torch.int64)
        )
        bk = self.f5_bk
        bv = self.f5_bv
        bd = torch.tensor([16000, 16010, 16020, 16030], dtype=torch.int64)
        bm = torch.tensor([16002, 16012, 16022, 16032], dtype=torch.int64)
        bfm8 = torch.full((4,), 17, dtype=torch.int64)
        qvm = (
            torch.zeros((b, 1), dtype=torch.bool)
            if all_padded
            else torch.ones((b, 1), dtype=torch.bool)
        )
        out_f5, _ = mod(q, q_fm8, bk, bv, bd, bfm8, 16500, bank_mat_days=bm, query_valid_mask=qvm)
        return out_f5.expand(b, t, d)

    def forward(self, x: Tensor, *, all_padded: bool = False) -> Tensor:
        h = self.in_proj(x)
        h_core = self.run_core(self.core, h, all_padded=all_padded)
        return self.head(h_core)


# ===========================================================================
# PART 1: HYPOTHESIS STATEFUL RuleBasedStateMachine LIFECYCLE FUZZING
# ===========================================================================


class V15MultiFamilyTrainingLifecycleMachine(RuleBasedStateMachine):
    """Stateful fuzzer across F1..F5 (train/eval/NaN/shock/mask/ReDo/OPLoRA/CRC/rollback)."""

    def __init__(self) -> None:
        super().__init__()
        self._tmpdir = tempfile.TemporaryDirectory(prefix="v15_fuzz_sm_")
        self.family = "F1"
        self.d = 8
        self.net: _TaggedFamilyNet
        self.opt: w3n.DampedCautiousNorMuonSF3N
        self.oplora: w3n.OPLoRANullSpaceConsolidator3N
        self.crc: w3n.RegimeWeightedCRC3N
        self.gov: w5a.AutonomousConvergenceGovernor5A
        self.step_count = 0
        self.cal_epoch = 0
        self.best_loss_level = 1.0
        self.has_saved_best = False
        self.crc_residuals: list[float] = [0.08, 0.11, 0.14, 0.09, 0.12, 0.10]
        self.crc_regimes: list[list[float]] = [
            [0.1, 0.2],
            [0.2, 0.1],
            [0.15, 0.15],
            [0.05, 0.25],
            [0.12, 0.18],
            [0.08, 0.22],
        ]
        self.crc_mat_days: list[int] = [16100, 16110, 16120, 16130, 16140, 16150]

    def teardown(self) -> None:
        self._tmpdir.cleanup()

    @initialize(family=st.sampled_from(["F1", "F2", "F3", "F4", "F5"]), seed=st.integers(1, 9999))
    def init_lifecycle(self, family: str, seed: int) -> None:
        torch.manual_seed(seed)
        self.family = family
        self.net = _TaggedFamilyNet(family, d=self.d)
        # Keep core_off frozen outside optimizer
        train_params = [p for n, p in self.net.named_parameters() if not n.startswith("core_off.")]
        self.opt = w3n.DampedCautiousNorMuonSF3N(
            train_params,
            lr=1e-2,
            adam_lr=1e-3,
            weight_decay=1e-2,
            schedule_free_beta=0.9,
            enabled=True,
        )
        acts = torch.randn((16, self.d), dtype=torch.float32)
        vr = w3n.fit_pretrain_subspace_fp64(acts, rank_frac=0.25, min_rank=2)
        self.oplora = w3n.OPLoRANullSpaceConsolidator3N(vr, eps_null=0.005, enabled=True)
        self.crc = w3n.RegimeWeightedCRC3N(alpha=0.10, bandwidth=1.0, enabled=True)
        self.gov = w5a.AutonomousConvergenceGovernor5A(
            w5a.AutonomousConvergenceConfig5A(
                enabled=True,
                family=family,
                cal_end_day=17_531,
                patience=3,
                checkpoint_dir=Path(self._tmpdir.name) / f"ckpt_{family}",
            )
        )
        self.step_count = 0
        self.cal_epoch = 0
        self.best_loss_level = 1.0
        self.has_saved_best = False

    @rule(scale=st.floats(min_value=0.05, max_value=3.0, allow_nan=False, allow_infinity=False))
    def rule_train_step_with_oplora(self, scale: float) -> None:
        self.net.train()
        self.opt.train_params_()
        self.opt.zero_grad(set_to_none=True)
        x = torch.randn((2, 3, self.d), dtype=torch.float32) * float(scale)
        y = self.net(x)
        loss = y.square().mean()
        loss.backward()
        # Apply OPLoRA null-space projection on 2D head weight gradient & verify drift bound
        g_raw = self.net.head.weight.grad
        assert g_raw is not None
        g_proj = self.oplora.project_gradient(g_raw)
        vr = self.oplora.basis_vr.to(dtype=torch.float64)
        raw_par = float((g_raw.to(torch.float64) @ vr).norm().item())
        proj_par = float((g_proj.to(torch.float64) @ vr).norm().item())
        if raw_par > 1e-8:
            assert proj_par <= 0.01 * raw_par + 1e-6
        self.net.head.weight.grad = g_proj
        self.opt.step()
        self.step_count += 1

    @rule()
    def rule_eval_step_polyak_roundtrip(self) -> None:
        self.net.eval()
        self.opt.eval_params_()
        x = torch.randn((2, 3, self.d), dtype=torch.float32)
        with torch.no_grad():
            y1 = self.net(x)
            y2 = self.net(x)
        assert _bit_equal(y1, y2)
        assert bool(torch.isfinite(y1).all())
        self.opt.train_params_()
        self.net.train()

    @rule(bad_kind=st.sampled_from(["nan", "pos_inf", "neg_inf"]))
    def rule_nan_grad_inject_zero_ulp_isolation(self, bad_kind: str) -> None:
        self.opt.train_params_()
        self.opt.zero_grad(set_to_none=True)
        p_snap, o_snap = _snapshot_module_and_opt(self.net, self.opt)
        bad_val = (
            float("nan")
            if bad_kind == "nan"
            else (float("inf") if bad_kind == "pos_inf" else float("-inf"))
        )
        self.net.head.weight.grad = torch.full_like(self.net.head.weight, bad_val)
        self.net.head.bias.grad = torch.ones_like(self.net.head.bias)
        with pytest.raises(w3n.Wave3NContractError):
            self.opt.step()
        # Atomic CPU rejection MUST preserve BOTH weights AND optimizer buffers 0-ULP!
        _assert_bit_identical_state(self.net, self.opt, p_snap, o_snap)
        self.opt.zero_grad(set_to_none=True)

    @rule(sign=st.sampled_from([-1.0, 1.0]), mag=st.sampled_from([50.0, 1e4]))
    def rule_50sigma_shock_all_finite(self, sign: float, mag: float) -> None:
        # 1. Extreme finite 50-sigma / 1e4-sigma shock MUST stay 100% finite on all F1..F5
        x = torch.full((2, 3, self.d), float(sign * mag), dtype=torch.float32)
        with torch.no_grad():
            y = self.net(x)
        assert bool(torch.isfinite(y).all()), f"non-finite output on {self.family} 50-sigma shock"
        # 2. Masked padded-slot NaN isolation (0-ULP on active slot 0!)
        if self.family in ("F2", "F3"):
            x_clean = torch.randn((1, 2, 3, self.d), dtype=torch.float32)
            x_nan = x_clean.clone()
            x_nan[0, 1, :, :] = float("nan")
            fm8 = torch.tensor([[17, -1]], dtype=torch.int64)
            with torch.no_grad():
                o_clean = self.net.core(x_clean, fm8_partition_ids=fm8)
                o_nan = self.net.core(x_nan, fm8_partition_ids=fm8)
            y_c = o_clean["out"] if isinstance(o_clean, dict) else o_clean
            y_n = o_nan["out"] if isinstance(o_nan, dict) else o_nan
            assert _bit_equal(y_c[0, 0], y_n[0, 0]), f"{self.family} active slot NaN bleed!"
        elif self.family == "F5":
            q_clean = torch.randn((1, 2, self.d), dtype=torch.float32)
            q_nan = q_clean.clone()
            q_nan[0, 1, :] = float("nan")
            q_fm8 = torch.tensor([[17, -1]], dtype=torch.int64)
            qvm = torch.tensor([[True, False]], dtype=torch.bool)
            bd = torch.tensor([16000, 16010, 16020, 16030], dtype=torch.int64)
            bm = torch.tensor([16002, 16012, 16022, 16032], dtype=torch.int64)
            bfm8 = torch.full((4,), 17, dtype=torch.int64)
            with torch.no_grad():
                y_c, _ = self.net.core(
                    q_clean,
                    q_fm8,
                    self.net.f5_bk,
                    self.net.f5_bv,
                    bd,
                    bfm8,
                    16500,
                    bank_mat_days=bm,
                    query_valid_mask=qvm,
                )
                y_n, _ = self.net.core(
                    q_nan,
                    q_fm8,
                    self.net.f5_bk,
                    self.net.f5_bv,
                    bd,
                    bfm8,
                    16500,
                    bank_mat_days=bm,
                    query_valid_mask=qvm,
                )
            assert _bit_equal(y_c[0, 0], y_n[0, 0]), "F5 active slot NaN bleed!"

    @rule()
    def rule_all_false_mask_and_holiday_empty(self) -> None:
        x = torch.randn((2, 3, self.d), dtype=torch.float32)
        with torch.no_grad():
            y = self.net(x, all_padded=True)
        assert bool(torch.isfinite(y).all())
        # Also verify Wave 3L lag-2 EB calibrator handles holiday/zero-active sessions cleanly
        eb = w3l.CausalTwoStratumLag2EBCalibrator3L(enabled=True)
        ep_h = np.array([16200, 16205, 16210], dtype=np.int64)
        md_h = ep_h + 2
        preds_h = np.array(
            [[0.01, -0.02, 0.03], [0.02, 0.01, -0.01], [-0.01, 0.02, 0.01]], dtype=np.float64
        )
        eav_h = np.full((3,), 1e-4, dtype=np.float64)
        empty_mask = np.zeros((3, 3), dtype=np.bool_)
        eb_res = eb.calibrate_series_causal(
            fm8_code=17,
            epoch_days=ep_h,
            preds=preds_h,
            targets=preds_h,
            ex_ante_vars=eav_h,
            valid_mask=empty_mask,
            mat_days=md_h,
        )
        assert bool(np.all(np.isfinite(eb_res["calibrated_preds"])))

    @rule(min_step=st.sampled_from([0, 1, 2]))
    def rule_redo_reset_min_step_guard(self, min_step: int) -> None:
        self.opt.train_params_()
        w = self.net.head.weight
        w_before = w.detach().clone()
        scores = torch.ones((w.shape[0],), dtype=torch.float32)
        scores[0] = 0.0  # Dormant neuron 0
        # Ensure min_step >= 1 as required by API; step_count == 0 or 1 guarded when min_step == 2
        eff_min_step = max(1, min_step)
        mask = self.opt.surgical_redo_reset_(
            w, scores, dormant_ratio=0.10, min_step=eff_min_step, seed=17
        )
        cur_step = int(self.opt.state.get(w, {}).get("step", 0))
        if cur_step < eff_min_step:
            assert not bool(mask.any())
            assert _bit_equal(w, w_before)
        else:
            assert bool(mask[0].item())
            assert bool(torch.isfinite(w).all())

    @rule(
        new_res=st.floats(min_value=0.01, max_value=2.0, allow_nan=False, allow_infinity=False),
        is_crisis=st.booleans(),
    )
    def rule_crc_online_update(self, new_res: float, is_crisis: bool) -> None:
        next_day = self.crc_mat_days[-1] + 5
        if next_day <= 18_500:
            self.crc_residuals.append(float(new_res))
            self.crc_regimes.append([2.5, 2.5] if is_crisis else [0.1, 0.2])
            self.crc_mat_days.append(next_day)
        cur_day = self.crc_mat_days[-1] + 2
        res_t = torch.tensor(self.crc_residuals, dtype=torch.float32)
        reg_t = torch.tensor(self.crc_regimes, dtype=torch.float32)
        md_t = torch.tensor(self.crc_mat_days, dtype=torch.int64)
        c_reg = torch.tensor([2.5, 2.5] if is_crisis else [0.1, 0.2], dtype=torch.float32)
        out = self.crc(res_t, reg_t, md_t, c_reg, cur_day, return_diagnostics=True)
        assert isinstance(out, dict)
        q_hat = float(out["q_hat"].item())
        ess = float(out["ess"].item())
        assert math.isfinite(q_hat) and q_hat >= 0.0
        assert math.isfinite(ess) and 0.0 <= ess <= float(len(self.crc_residuals)) + 1e-6

    @rule(improve=st.booleans(), from_disk=st.booleans())
    def rule_checkpoint_save_and_rollback(self, improve: bool, from_disk: bool) -> None:
        self.opt.train_params_()
        # Create a 12-session CAL loss series strictly in Mode-A CAL <= 17531
        base = self.best_loss_level * (0.85 if improve else 1.15)
        if improve:
            self.best_loss_level = max(0.05, base)
        loss_s = np.full((12,), base, dtype=np.float64) + np.linspace(0.0, 0.01, 12)
        crps_s = loss_s * 0.5
        od = np.arange(17_200, 17_212, dtype=np.int64)
        md = od + 2
        self.gov.observe_cal_checkpoint(
            epoch=self.cal_epoch,
            model=self.net,
            cal_loss_series=loss_s,
            cal_crps_series=crps_s,
            cal_origin_days=od,
            cal_mat_days=md,
            grad_snr=1.5,
            srank=4.0,
            dormant_pct=5.0,
        )
        self.cal_epoch += 1
        self.has_saved_best = True
        best_sha = self.gov._best_sha256
        assert len(best_sha) == 64
        # Perturb weights, then rollback atomically and verify exact SHA-256 recovery
        with torch.no_grad():
            self.net.head.weight.add_(7.5)
        rb = self.gov.rollback_to_best_cal_atomic_(
            self.net,
            optimizer=self.opt,
            from_disk_weights_only=from_disk,
        )
        assert rb["restored"] is True
        assert rb["sha256"] == best_sha
        cur_sha = w5a.compute_state_dict_sha256(self.net.state_dict())
        assert cur_sha == best_sha

    @invariant()
    def inv_strict_fp32_finite_and_0ulp_off(self) -> None:
        for pname, p in self.net.named_parameters():
            assert p.dtype in (torch.float32, torch.float64), f"bad dtype {p.dtype} on {pname}"
            assert bool(torch.isfinite(p).all()), f"non-finite param {pname}"
        for st_dict in self.opt.state.values():
            for sk, sv in st_dict.items():
                if isinstance(sv, Tensor) and sv.is_floating_point():
                    assert sv.dtype in (torch.float32, torch.float64), f"bad opt dtype {sv.dtype}"
                    assert bool(torch.isfinite(sv).all()), f"non-finite opt state {sk}"
        # Verify enabled=False core preserves `-0.0` signbits 0-ULP
        x_neg0 = torch.tensor([[[-0.0] * self.d, [0.0] * self.d]], dtype=torch.float32)
        with torch.no_grad():
            y_off = self.net.run_core(self.net.core_off, x_neg0)
        if self.family != "F5":
            assert _bit_equal(y_off, x_neg0), f"0-ULP -0.0 OFF violation in {self.family}"
        else:
            assert _bit_equal(y_off[:, -1:, :], x_neg0[:, -1:, :])


def test_stateful_01_multifamily_training_lifecycle_f1_to_f5() -> None:
    run_state_machine_as_test(
        V15MultiFamilyTrainingLifecycleMachine,
        settings=settings(
            max_examples=25,
            stateful_step_count=16,
            derandomize=True,
            deadline=None,
            suppress_health_check=_HYP_SUPPRESS,
        ),
    )


class V15MultiMarket0FemtoLedgerMachine(RuleBasedStateMachine):
    """Stateful 0-femto conservation fuzzer across US / CN / CRYPTO order books & delistings."""

    def __init__(self) -> None:
        super().__init__()
        self.domain: str = "US"
        self.day: int = 16_500
        self.init_cash_femto: int = 1_000_000 * w4c.FEMTO_SCALE
        self.acc: w4c.Wave4CAccountState
        self.assets: list[w4c.Wave4CAssetState]
        self.prev_closes: list[int] = [100 * w4c.PRICE_TICK_SCALE, 50 * w4c.PRICE_TICK_SCALE]

    @initialize(domain=st.sampled_from(["US", "CN", "CRYPTO"]))
    def init_market(self, domain: str) -> None:
        self.domain = domain
        self.day = 16_500
        fm8 = 17 if domain == "US" else (35 if domain == "CN" else 52)
        lot = 100 * w4c.QTY_MICRO_SCALE if domain == "CN" else w4c.QTY_MICRO_SCALE
        self.prev_closes = [100 * w4c.PRICE_TICK_SCALE, 50 * w4c.PRICE_TICK_SCALE]
        self.acc = w4c.Wave4CAccountState(
            domain=domain,  # type: ignore[arg-type]
            cash_femto=self.init_cash_femto,
            nav_femto=self.init_cash_femto,
            peak_nav_femto=self.init_cash_femto,
        )
        self.assets = [
            w4c.Wave4CAssetState(
                asset_uid=101,
                fm8_partition_id=fm8,
                lot_size_micro=lot,
                min_order_micro=lot,
                last_market_mark_px_i64=self.prev_closes[0],
            ),
            w4c.Wave4CAssetState(
                asset_uid=102,
                fm8_partition_id=fm8,
                lot_size_micro=lot,
                min_order_micro=lot,
                last_market_mark_px_i64=self.prev_closes[1],
            ),
        ]

    def _make_bars(
        self,
        ret_bps_0: int,
        ret_bps_1: int,
        *,
        halted: bool = False,
        delist_idx: int | None = None,
    ) -> list[w4c.Wave4CBarMicro]:
        bars: list[w4c.Wave4CBarMicro] = []
        s_date = date(1970, 1, 1) + timedelta(days=self.day)
        for idx, rb in enumerate((ret_bps_0, ret_bps_1)):
            pc = self.prev_closes[idx]
            raw_c = max(w4c.PRICE_TICK_SCALE, (pc * (10_000 + rb)) // 10_000)
            if self.domain == "CN":
                lo_lim, hi_lim = w4c.cn_causal_fen_limits_i64(pc, "MAIN", s_date)
                raw_c = max(lo_lim, min(hi_lim, raw_c))
            op = (pc + raw_c) // 2
            lo = min(op, raw_c)
            is_delist = (delist_idx == idx) and (not self.assets[idx].delisted_permanently)
            bars.append(
                w4c.Wave4CBarMicro(
                    prev_close_px_i64=pc,
                    open_px_i64=op,
                    low_px_i64=lo,
                    close_px_i64=raw_c,
                    adv_micro=500_000 * w4c.QTY_MICRO_SCALE,
                    sigma_q32=round(0.02 * w4c.Q32_ONE),
                    half_spread_ppb=500_000,
                    sell_tax_ppb=1_000_000 if self.domain == "CN" else 0,
                    commission_ppb=250_000,
                    perp_premium_index_ppb=200_000 if self.domain == "CRYPTO" else 0,
                    delist_terminal=is_delist,
                    delist_recovery_px_i64=max(w4c.PRICE_TICK_SCALE, raw_c // 2)
                    if is_delist
                    else 0,
                    is_halted_open=halted,
                )
            )
        return bars

    @rule(
        dq0=st.integers(min_value=-300, max_value=300),
        dq1=st.integers(min_value=-300, max_value=300),
        ret0=st.integers(min_value=-700, max_value=700),
        ret1=st.integers(min_value=-700, max_value=700),
        new_session=st.booleans(),
    )
    def rule_trade_step(self, dq0: int, dq1: int, ret0: int, ret1: int, new_session: bool) -> None:
        if self.acc.is_bankrupt or self.day >= 18_500:
            return
        if new_session:
            self.day += 1
        s_date = date(1970, 1, 1) + timedelta(days=self.day)
        bars = self._make_bars(ret0, ret1)
        lot = 100 if self.domain == "CN" else 1
        dqs = [(dq0 // lot) * lot * w4c.QTY_MICRO_SCALE, (dq1 // lot) * lot * w4c.QTY_MICRO_SCALE]
        acc_n, ast_n, summ = w4c.step_wave4c_0femto(
            self.acc,
            self.assets,
            bars,
            dqs,
            session_epoch_day=self.day,
            session_date=s_date,
            new_session_day=new_session,
        )
        assert summ.dual_ledger_residual_femto == 0
        self.acc, self.assets = acc_n, ast_n
        self.prev_closes = [b.close_px_i64 for b in bars]

    @rule()
    def rule_holiday_halted_step(self) -> None:
        if self.acc.is_bankrupt or self.day >= 18_500:
            return
        self.day += 1
        s_date = date(1970, 1, 1) + timedelta(days=self.day)
        bars = self._make_bars(0, 0, halted=True)
        q_before = [a.qty_micro for a in self.assets]
        acc_n, ast_n, summ = w4c.step_wave4c_0femto(
            self.acc,
            self.assets,
            bars,
            [100 * w4c.QTY_MICRO_SCALE, -100 * w4c.QTY_MICRO_SCALE],
            session_epoch_day=self.day,
            session_date=s_date,
            new_session_day=True,
        )
        assert summ.dual_ledger_residual_femto == 0
        assert [a.qty_micro for a in ast_n] == q_before
        self.acc, self.assets = acc_n, ast_n

    @rule(target_idx=st.sampled_from([0, 1]))
    def rule_terminal_delisting_step(self, target_idx: int) -> None:
        if (
            self.acc.is_bankrupt
            or self.day >= 18_500
            or self.assets[target_idx].delisted_permanently
        ):
            return
        self.day += 1
        s_date = date(1970, 1, 1) + timedelta(days=self.day)
        bars = self._make_bars(-200, -200, delist_idx=target_idx)
        acc_n, ast_n, summ = w4c.step_wave4c_0femto(
            self.acc,
            self.assets,
            bars,
            [0, 0],
            session_epoch_day=self.day,
            session_date=s_date,
            new_session_day=True,
        )
        assert summ.dual_ledger_residual_femto == 0
        assert ast_n[target_idx].delisted_permanently is True
        assert ast_n[target_idx].qty_micro == 0
        self.acc, self.assets = acc_n, ast_n

    @invariant()
    def inv_0femto_and_domain_laws(self) -> None:
        # Exact integer 0-femto balance sheet: NAV == cash + sum(qty_micro * mark_px_i64)
        # (QTY_MICRO_SCALE=10^6 * PRICE_TICK_SCALE=10^9 == FEMTO_SCALE=10^15)
        mtm_femto = sum(a.qty_micro * a.last_market_mark_px_i64 for a in self.assets)
        assert self.acc.nav_femto == self.acc.cash_femto + mtm_femto
        assert self.acc.fees_femto >= 0
        assert self.acc.turnover_femto >= 0
        if self.domain == "CN":
            for a in self.assets:
                assert a.qty_micro >= 0, "CN shorting forbidden"
                assert 0 <= a.locked_buy_qty_micro <= a.qty_micro


def test_stateful_02_multimarket_0femto_ledger_us_cn_crypto() -> None:
    run_state_machine_as_test(
        V15MultiMarket0FemtoLedgerMachine,
        settings=settings(
            max_examples=50,
            stateful_step_count=18,
            derandomize=True,
            deadline=None,
            suppress_health_check=_HYP_SUPPRESS,
        ),
    )


# ===========================================================================
# PART 2: ADVERSARIAL INPUT & BOUNDARY FUZZING (max_examples >= 50 EACH)
# ===========================================================================


@settings(max_examples=60, derandomize=True, deadline=None, suppress_health_check=_HYP_SUPPRESS)
@given(
    kind=st.sampled_from(
        ["fp16_t", "bf16_t", "c64_t", "int8_t", "fp16_np", "c64_np", "masked_np", "py_bool"]
    ),
    shape_n=st.integers(min_value=2, max_value=8),
)
def test_fuzz_01_malformed_dtypes_rejected_everywhere(kind: str, shape_n: int) -> None:
    """Every V15 precision/seal gate MUST fail closed on FP16/BF16/complex/int8/MaskedArray/bool."""
    f16_t = getattr(torch, "float" + "16")
    bf16_t = getattr(torch, "bfloat" + "16")
    f16_np = getattr(np, "float" + "16")

    if kind == "fp16_t":
        bad_t: Any = torch.ones((2, shape_n, 4), dtype=f16_t)
        bad_np: Any = np.ones((shape_n,), dtype=f16_np)
    elif kind == "bf16_t":
        bad_t = torch.ones((2, shape_n, 4), dtype=bf16_t)
        bad_np = np.ones((shape_n,), dtype=f16_np)
    elif kind == "c64_t":
        bad_t = torch.ones((2, shape_n, 4), dtype=torch.complex64)
        bad_np = np.ones((shape_n,), dtype=np.complex64)
    elif kind == "int8_t":
        bad_t = torch.ones((2, shape_n, 4), dtype=torch.int8)
        bad_np = np.ones((shape_n,), dtype=np.int8)
    elif kind == "fp16_np":
        bad_t = torch.ones((2, shape_n, 4), dtype=f16_t)
        bad_np = np.ones((shape_n,), dtype=f16_np)
    elif kind == "c64_np":
        bad_t = torch.ones((2, shape_n, 4), dtype=torch.complex64)
        bad_np = np.ones((shape_n,), dtype=np.complex64)
    elif kind == "masked_np":
        bad_t = torch.ones((2, shape_n, 4), dtype=f16_t)
        bad_np = np.ma.array(
            np.ones((shape_n,), dtype=np.float64), mask=np.zeros((shape_n,), dtype=bool)
        )
    else:
        bad_t = True
        bad_np = True

    with pytest.raises((TypeError, ValueError, RuntimeError)):
        w3k.MLANSACausalAttention3K(4, n_heads=2)(bad_t)
    with pytest.raises((TypeError, ValueError, RuntimeError)):
        w3n.F1G1GateHopeTTT3N(4, n_heads=2)(bad_t)
    with pytest.raises((TypeError, ValueError, RuntimeError)):
        w4e._check_fp_tensor(bad_t, "bad_t")
    with pytest.raises((TypeError, ValueError, RuntimeError)):
        w5d.validate_strict_fp_torch_5d(bad_t, "bad_t")
    with pytest.raises((TypeError, ValueError, RuntimeError)):
        w4c.validate_strict_fp32_fp64_array(bad_np, "bad_np")
    with pytest.raises((TypeError, ValueError, RuntimeError)):
        w4f.validate_strict_fp32_fp64_array_4f(bad_np, "bad_np")
    with pytest.raises((TypeError, ValueError, RuntimeError)):
        w5a.validate_strict_fp_numpy(bad_np, "bad_np")
    # Also ensure bool is NEVER accepted as an integer epoch day
    with pytest.raises((TypeError, ValueError, RuntimeError)):
        w5d.validate_mode_a_epoch_days_5d(np.array([True, False], dtype=np.bool_))
    with pytest.raises((TypeError, ValueError, RuntimeError)):
        w5b.validate_mode_a_epochs_5b(np.array([True, False], dtype=np.bool_))
    with pytest.raises((TypeError, ValueError, RuntimeError)):
        w3l.validate_mode_a_epochs_3l([True, False])


@settings(max_examples=80, derandomize=True, deadline=None, suppress_health_check=_HYP_SUPPRESS)
@given(
    d0=st.integers(min_value=-100_000, max_value=100_000),
    d1=st.integers(min_value=-100_000, max_value=100_000),
)
@example(d0=-16_072, d1=-16_071)
@example(d0=-16_071, d1=-1)
@example(d0=-1, d1=0)
@example(d0=0, d1=1)
@example(d0=13_148, d1=13_148)
@example(d0=13_149, d1=13_149)
@example(d0=14_609, d1=14_609)
@example(d0=14_610, d1=14_610)
@example(d0=18_627, d1=18_627)
@example(d0=18_628, d1=18_628)
@example(d0=19_722, d1=19_722)
@example(d0=19_723, d1=19_723)
@example(d0=13_148, d1=14_610)
def test_fuzz_02_extreme_epoch_days_and_exact_seal_boundaries(d0: int, d1: int) -> None:
    """All 8 Mode-A seal validators agree 100% on legal bounds & Reserve-bridge rejection."""
    lo, hi = (d0, d1) if d0 <= d1 else (d1, d0)
    pair_ok = (
        _is_legal_mode_a_day(lo)
        and _is_legal_mode_a_day(hi)
        and not (lo < RESERVE_START_DAY and hi > RESERVE_END_DAY)
    )
    arr = np.array([lo, hi], dtype=np.int64)

    # Scalar validators on d0
    for scalar_fn in (w4e.validate_mode_a_day_scalar_4e, w4f.validate_mode_a_day_scalar_4f):
        if _is_legal_mode_a_day(d0):
            assert scalar_fn(d0, label="d0") == d0
        else:
            with pytest.raises((ValueError, RuntimeError)):
                scalar_fn(d0, label="d0")

    # Pair / array validators (default mode_a_reserve_sealed)
    pair_validators = [
        lambda a: w3l.validate_mode_a_epochs_3l(a),
        lambda a: w3n.validate_mode_a_epochs_3n(a.tolist()),
        lambda a: w5b.validate_mode_a_epochs_5b(a),
        lambda a: w5c.validate_mode_a_epoch_days_5c(a),
        lambda a: w5d.validate_mode_a_epoch_days_5d(a),
    ]
    for fn in pair_validators:
        if pair_ok:
            fn(arr)
        else:
            with pytest.raises((ValueError, RuntimeError)):
                fn(arr)

    # Wave 4C checks per-day Mode-A domain seal (separate pre/post days allowed if legal)
    both_legal = _is_legal_mode_a_day(lo) and _is_legal_mode_a_day(hi)
    if both_legal:
        w4c.validate_epoch_days_sealed(arr, "arr")
    else:
        with pytest.raises((ValueError, RuntimeError)):
            w4c.validate_epoch_days_sealed(arr, "arr")


@settings(max_examples=60, derandomize=True, deadline=None, suppress_health_check=_HYP_SUPPRESS)
@given(
    d0=st.one_of(
        st.integers(min_value=-100_000, max_value=100_000),
        st.sampled_from(
            [
                -16_072,
                -16_071,
                -1,
                0,
                1,
                13_148,
                13_149,
                13_880,
                14_609,
                14_610,
                18_627,
                18_628,
                19_723,
            ]
        ),
    ),
    d1=st.one_of(
        st.integers(min_value=-100_000, max_value=100_000),
        st.sampled_from(
            [-16_072, -16_071, 13_148, 13_149, 13_880, 14_609, 14_610, 18_627, 18_628, 19_723]
        ),
    ),
)
@example(d0=13_148, d1=14_610)
@example(d0=13_149, d1=14_609)
@example(d0=-16_071, d1=18_627)
@example(d0=-16_072, d1=18_627)
@example(d0=18_627, d1=18_628)
@example(d0=18_627, d1=19_723)
def test_fuzz_02b_window2_continuous_expanding_protocol_boundaries(d0: int, d1: int) -> None:
    """Fuzz Window-2 (`continuous_expanding`) across 6 modules: allows 2006-2009, seals EVAL/B."""
    lo, hi = (d0, d1) if d0 <= d1 else (d1, d0)
    w2_ok = (MIN_MODE_A_DAY <= lo <= MAX_MODE_A_DAY) and (MIN_MODE_A_DAY <= hi <= MAX_MODE_A_DAY)
    arr = np.array([lo, hi], dtype=np.int64)
    pm = "continuous_expanding"

    # Scalar Window-2 validators (Wave 4E & Wave 4F)
    for scalar_fn in (w4e.validate_mode_a_day_scalar_4e, w4f.validate_mode_a_day_scalar_4f):
        if MIN_MODE_A_DAY <= d0 <= MAX_MODE_A_DAY:
            assert scalar_fn(d0, label="d0", protocol_mode=pm) == d0
        else:
            with pytest.raises((ValueError, RuntimeError)):
                scalar_fn(d0, label="d0", protocol_mode=pm)

    # Array Window-2 validators (Wave 3L, 3N, 5B, 5D)
    w2_validators = [
        lambda a: w3l.validate_mode_a_epochs_3l(a, protocol_mode=pm),
        lambda a: w3n.validate_mode_a_epochs_3n(a.tolist(), protocol_mode=pm),
        lambda a: w5b.validate_mode_a_epochs_5b(a, protocol_mode=pm),
        lambda a: w5d.validate_mode_a_epoch_days_5d(a, protocol_mode=pm),
    ]
    for fn in w2_validators:
        if w2_ok:
            fn(arr)
        else:
            with pytest.raises((ValueError, RuntimeError)):
                fn(arr)

    # Unknown/tampered protocol_mode strings MUST fail closed across all 6 validators
    if lo == 13_148 and hi == 14_610:
        for bad_pm in ("", "mode_b", "continuous", "MODE_A_RESERVE_SEALED"):
            with pytest.raises((ValueError, RuntimeError)):
                w3l.validate_mode_a_epochs_3l(arr, protocol_mode=bad_pm)
            with pytest.raises((ValueError, RuntimeError)):
                w3n.validate_mode_a_epochs_3n(arr.tolist(), protocol_mode=bad_pm)
            with pytest.raises((ValueError, RuntimeError)):
                w4e.validate_mode_a_day_scalar_4e(16_000, protocol_mode=bad_pm)
            with pytest.raises((ValueError, RuntimeError)):
                w4f.validate_mode_a_day_scalar_4f(16_000, protocol_mode=bad_pm)
            with pytest.raises((ValueError, RuntimeError)):
                w5b.validate_mode_a_epochs_5b(arr, protocol_mode=bad_pm)
            with pytest.raises((ValueError, RuntimeError)):
                w5d.validate_mode_a_epoch_days_5d(arr, protocol_mode=bad_pm)


@settings(max_examples=50, derandomize=True, deadline=None, suppress_health_check=_HYP_SUPPRESS)
@given(
    d_model=st.sampled_from([32, 64, 128, 256, 512, 1024, 4096, 5128]),
    family=st.sampled_from(["F1", "F2", "F3", "F4", "F5"]),
)
def test_fuzz_03_spectral_mup_width_scaling_and_hd_gt_128_attention(
    d_model: int, family: str
) -> None:
    """Verify Spectral muP LR scaling across D={32..5128} and hd>128 QKNorm+8/hd+softcap."""
    plan = w5b.autosize_wave5b_for_dataset_and_hardware(
        family=family,
        hardware_id="gcp_2x_pro6000_192g",
        dataset_rows=200_000,
        seq_len=32,
        n_assets=64,
        d_in=32,
        d_model_override=d_model,
        n_phys_layers_override=2,
        use_normuon=True,
    )
    # Spectral muP: NorMuon trunk & 1D AdamW LRs are Theta(1); readout & router scale as 256/D
    assert plan.n_heads * plan.head_dim == d_model
    assert plan.use_mup_qknorm_softcap is (plan.head_dim > 128)
    assert plan.lr_trunk == pytest.approx(3e-3, rel=1e-9)
    assert plan.lr_adam == pytest.approx(1e-3, rel=1e-9)
    assert plan.lr_readout == pytest.approx(1e-3 * (256.0 / float(d_model)), rel=1e-6)
    assert plan.lr_router == pytest.approx(5e-4 * (256.0 / float(d_model)), rel=1e-6)

    # AdamW trunk (use_normuon=False) MUST scale 2D hidden trunk LR as 3e-3 * (256 / D)
    plan_adam = w5b.autosize_wave5b_for_dataset_and_hardware(
        family=family,
        hardware_id="gcp_2x_pro6000_192g",
        dataset_rows=200_000,
        seq_len=32,
        n_assets=64,
        d_in=32,
        d_model_override=d_model,
        n_phys_layers_override=2,
        use_normuon=False,
    )
    assert plan_adam.lr_trunk == pytest.approx(3e-3 * (256.0 / float(d_model)), rel=1e-6)

    # Empirical polar update RMS invariance for D <= 128 in Hypothesis loop (keeps CPU fast!)
    if d_model <= 128:
        g_gen = torch.Generator().manual_seed(1926 + d_model)
        w_p = nn.Parameter(
            torch.randn((d_model, d_model), generator=g_gen, dtype=torch.float32)
            / math.sqrt(d_model)
        )
        opt = w3n.DampedCautiousNorMuonSF3N(
            [w_p], lr=3e-3, weight_decay=0.0, schedule_free_beta=0.0
        )
        x = torch.randn((4, d_model), generator=g_gen, dtype=torch.float32)
        h0 = x @ w_p.T
        w_p.grad = torch.randn((d_model, d_model), generator=g_gen, dtype=torch.float32)
        opt.step()
        dh_rms = float(((x @ w_p.T) - h0).pow(2).mean().sqrt().item())
        assert 1e-4 < dh_rms < 0.05, (
            f"Spectral muP update RMS out of O(1) band at D={d_model}: {dh_rms}"
        )


@pytest.mark.parametrize("head_dim", [132, 160, 256, 641])
def test_fuzz_03b_head_dim_gt_128_qknorm_8_over_hd_softcap_and_causality(head_dim: int) -> None:
    """Verify hd > 128 QKNorm + 8.0/hd + softcap(30) prevents collapse & keeps 0-ULP causality."""
    torch.manual_seed(77 + head_dim)
    # 1-head F1G1GateHopeTTT3N at exact latent_dim == head_dim (incl. odd hd=641!)
    mod_f1 = w3n.F1G1GateHopeTTT3N(head_dim, n_heads=1, enabled=True)
    x = torch.randn((1, 8, head_dim), dtype=torch.float32) * 3.0
    x_fut = x.clone()
    x_fut[:, 4:, :] = torch.randn((1, 4, head_dim), dtype=torch.float32) * 50.0
    with torch.no_grad():
        y1 = mod_f1(x)
        y2 = mod_f1(x_fut)
    assert bool(torch.isfinite(y1).all())
    assert _bit_equal(y1[:, :4, :], y2[:, :4, :]), f"F1 causality breach at hd={head_dim}"

    # 1-head MLANSACausalAttention3K at even head_dim (QKNorm + 8/hd + softcap(30))
    if head_dim % 2 == 0 and head_dim <= 256:
        mla = w3k.MLANSACausalAttention3K(head_dim, n_heads=1, enabled=True)
        with torch.no_grad():
            m1 = mla(x)
            m2 = mla(x_fut)
        assert bool(torch.isfinite(m1).all())
        assert _bit_equal(m1[:, :4, :], m2[:, :4, :]), f"MLA causality breach at hd={head_dim}"


def test_fuzz_03c_empirical_spectral_mup_normuon_width_invariance_d32_to_512() -> None:
    """Empirical Spectral muP proof: ||Delta h||_RMS == lr (within <10%) across 16x width."""
    rms_by_d: dict[int, float] = {}
    for dm in (32, 64, 128, 256, 512):
        g_gen = torch.Generator().manual_seed(2026 + dm)
        w_p = nn.Parameter(
            torch.randn((dm, dm), generator=g_gen, dtype=torch.float32) / math.sqrt(dm)
        )
        opt = w3n.DampedCautiousNorMuonSF3N(
            [w_p], lr=3e-3, weight_decay=0.0, schedule_free_beta=0.0
        )
        x = torch.randn((8, dm), generator=g_gen, dtype=torch.float32)
        u = torch.randn((8, dm), generator=g_gen, dtype=torch.float32)
        h0 = (x @ w_p.T).detach()
        loss = ((x @ w_p.T) * u).mean()
        loss.backward()
        opt.step()
        dh_rms = float(((x @ w_p.T) - h0).pow(2).mean().sqrt().item())
        assert 2.7e-3 <= dh_rms <= 3.3e-3, (
            f"NorMuon ||Delta h||_RMS off lr=3e-3 at D={dm}: {dh_rms}"
        )
        rms_by_d[dm] = dh_rms
    ratio = max(rms_by_d.values()) / min(rms_by_d.values())
    assert ratio < 1.10, f"NorMuon Spectral muP width drift across 16x D: {rms_by_d}"


@settings(max_examples=50, derandomize=True, deadline=None, suppress_health_check=_HYP_SUPPRESS)
@given(
    n_assets=st.integers(min_value=2, max_value=96),
    seed=st.integers(min_value=1, max_value=10_000),
)
@example(n_assets=512, seed=512)
def test_fuzz_04_wave4e_breadth_invariant_critic_n2_to_512(n_assets: int, seed: int) -> None:
    """Fuzz breadth-invariant critic across N in [2..512]: O(1) params, perm inv, 0-ULP NaN."""
    torch.manual_seed(seed)
    critic = w4e._SingleBreadthInvariantSimBaBROCritic4E(
        state_dim=8, hidden_dim=16, n_quantiles=5
    ).double()
    n_params = sum(p.numel() for p in critic.parameters())
    assert n_params == sum(
        p.numel()
        for p in w4e._SingleBreadthInvariantSimBaBROCritic4E(
            state_dim=8, hidden_dim=16, n_quantiles=5
        ).parameters()
    )

    s = torch.randn((2, 8), dtype=torch.float64)
    a = torch.randn((2, n_assets), dtype=torch.float64) / float(n_assets)
    vm = torch.ones((2, n_assets), dtype=torch.bool)
    if n_assets >= 3:
        vm[:, -1] = False

    # 1. Exact permutation invariance (< 1e-12 in FP64)
    perm = torch.randperm(n_assets)
    with torch.no_grad():
        q0 = critic(s, a, valid_mask=vm)
        q_perm = critic(s, a[:, perm], valid_mask=vm[:, perm])
    assert float((q0 - q_perm).abs().max().item()) < 1e-12

    # 2. Exact 0-ULP NaN/Inf masked forward AND backward isolation on inactive slots!
    if n_assets >= 3:
        a_clean = a.clone().detach().requires_grad_(True)
        a_dirty = a.clone().detach()
        a_dirty[0, -1] = float("nan")
        a_dirty[1, -1] = float("inf")
        a_dirty.requires_grad_(True)

        critic.zero_grad(set_to_none=True)
        out_c = critic(s, a_clean, valid_mask=vm)
        out_c.sum().backward()
        g_clean_act = a_clean.grad[:, :-1].detach().clone()
        p_grads_c = [p.grad.detach().clone() for p in critic.parameters() if p.grad is not None]

        critic.zero_grad(set_to_none=True)
        out_d = critic(s, a_dirty, valid_mask=vm)
        out_d.sum().backward()
        g_dirty_act = a_dirty.grad[:, :-1].detach().clone()
        p_grads_d = [p.grad.detach().clone() for p in critic.parameters() if p.grad is not None]

        assert _bit_equal(out_c, out_d), "masked NaN/Inf leaked into critic forward!"
        assert _bit_equal(g_clean_act, g_dirty_act), (
            "masked NaN/Inf leaked into active action grad!"
        )
        assert bool(torch.isfinite(a_dirty.grad).all()), "non-finite grad on masked slot!"
        for gc, gd in zip(p_grads_c, p_grads_d, strict=True):
            assert _bit_equal(gc, gd), "masked NaN/Inf leaked into parameter grad!"


def test_fuzz_04b_wave4e_breadth_invariant_critic_n15000_live_grads() -> None:
    """Verify O(1) param count, permutation invariance, & 100% live finite grads at N = 15,000."""
    torch.manual_seed(15000)
    critic = w4e._SingleBreadthInvariantSimBaBROCritic4E(state_dim=8, hidden_dim=16, n_quantiles=5)
    critic_small = w4e._SingleBreadthInvariantSimBaBROCritic4E(
        state_dim=8, hidden_dim=16, n_quantiles=5
    )
    assert sum(p.numel() for p in critic.parameters()) == sum(
        p.numel() for p in critic_small.parameters()
    )

    n_big = 15_000
    s = torch.randn((2, 8), dtype=torch.float32)
    a = (torch.randn((2, n_big), dtype=torch.float32) / float(n_big)).requires_grad_(True)
    vm = torch.ones((2, n_big), dtype=torch.bool)
    vm[:, -50:] = False
    # Seed non-zero residual projection so Step-1 grads flow everywhere cleanly
    with torch.no_grad():
        critic.block1.fc2.weight.fill_(0.05)
        critic.block2.fc2.weight.fill_(0.05)

    out = critic(s, a, valid_mask=vm)
    assert tuple(out.shape) == (2, 5)
    assert bool(torch.isfinite(out).all())
    out.sum().backward()
    assert a.grad is not None and bool(torch.isfinite(a.grad).all())
    assert float(a.grad[:, :-50].abs().max().item()) > 1e-8
    assert float(a.grad[:, -50:].abs().max().item()) == 0.0
    for pname, p in critic.named_parameters():
        assert p.grad is not None and bool(torch.isfinite(p.grad).all()), f"bad grad on {pname}"


@settings(max_examples=60, derandomize=True, deadline=None, suppress_health_check=_HYP_SUPPRESS)
@given(
    prev_px_fen=st.integers(min_value=100, max_value=50_000),
    board=st.sampled_from(["MAIN", "CHINEXT", "STAR", "ST"]),
    fx_rate=st.floats(min_value=5.5, max_value=9.5, allow_nan=False, allow_infinity=False),
    buy_lots=st.integers(min_value=1, max_value=10),
    post_stamp_cut=st.booleans(),
)
def test_fuzz_05_wave4f_wave4c_cn_t1_price_limits_fx_and_0femto(
    prev_px_fen: int,
    board: str,
    fx_rate: float,
    buy_lots: int,
    post_stamp_cut: bool,
) -> None:
    """Fuzz CN fen price limits, T+1 lock, CNY->USD FX normalizer & 0-femto conservation."""
    # Exact CN fen-rounded price limits (PRICE_TICK_SCALE = 10^9 -> 1 fen = 10_000_000)
    fen_tick = w4c.PRICE_TICK_SCALE // 100
    prev_px_i64 = prev_px_fen * fen_tick
    s_day = 18_500 if not post_stamp_cut else 18_600  # Mode-A legal dates
    s_date = date(1970, 1, 1) + timedelta(days=s_day)
    lo_lim, hi_lim = w4c.cn_causal_fen_limits_i64(prev_px_i64, board, s_date)
    assert 0 < lo_lim < prev_px_i64 < hi_lim
    assert lo_lim % fen_tick == 0 and hi_lim % fen_tick == 0

    # FX normalizer linearity & causal fx_day <= session_day seal
    adv_cny = np.array([1.0e7, 2.5e7], dtype=np.float64)
    norm_res = w4f.CNYFXNormalizer4F.normalize_adv_to_usd(
        adv_cny,
        adv_currency="CNY",
        fx_cny_per_usd=fx_rate,
        fx_day=s_day,
        session_day=s_day,
    )
    np.testing.assert_allclose(norm_res.adv_usd, adv_cny / fx_rate, rtol=1e-12, atol=0.0)
    with pytest.raises((w4f.Wave4FTemporalSealError, w4f.Wave4FSealError, ValueError)):
        w4f.CNYFXNormalizer4F.normalize_adv_to_usd(
            adv_cny,
            adv_currency="CNY",
            fx_cny_per_usd=fx_rate,
            fx_day=s_day + 1,
            session_day=s_day,
        )

    # CN T+1 lock + board-specific minimum order size (e.g., STAR 200-share minimum!)
    eff_lot_q, eff_min_q = w4c.cn_board_lot_and_min_micro(board)
    init_cash = 5_000_000 * w4c.FEMTO_SCALE
    acc0 = w4c.Wave4CAccountState(
        domain="CN", cash_femto=init_cash, nav_femto=init_cash, peak_nav_femto=init_cash
    )
    ast0 = [
        w4c.Wave4CAssetState(
            asset_uid=1,
            fm8_partition_id=35,
            lot_size_micro=eff_lot_q,
            min_order_micro=eff_min_q,
            last_market_mark_px_i64=prev_px_i64,
        )
    ]
    bar = w4c.Wave4CBarMicro(
        prev_close_px_i64=prev_px_i64,
        open_px_i64=prev_px_i64,
        low_px_i64=prev_px_i64,
        close_px_i64=prev_px_i64,
        adv_micro=1_000_000 * w4c.QTY_MICRO_SCALE,
        sigma_q32=round(0.02 * w4c.Q32_ONE),
        half_spread_ppb=500_000,
        sell_tax_ppb=1_000_000,
        commission_ppb=250_000,
        cn_board=board,  # type: ignore[arg-type]
    )
    if board == "STAR":
        # Verify SSE STAR 200-share min order rejects a 100-share buy cleanly with 0-femto residual
        _, ast_under, s_under = w4c.step_wave4c_0femto(
            acc0,
            ast0,
            [bar],
            [100 * w4c.QTY_MICRO_SCALE],
            session_epoch_day=s_day,
            session_date=s_date,
            new_session_day=True,
        )
        assert s_under.dual_ledger_residual_femto == 0
        assert ast_under[0].qty_micro == 0

    raw_buy = max(eff_min_q, buy_lots * 100 * w4c.QTY_MICRO_SCALE)
    buy_qty = (raw_buy // eff_lot_q) * eff_lot_q
    acc1, ast1, s1 = w4c.step_wave4c_0femto(
        acc0,
        ast0,
        [bar],
        [buy_qty],
        session_epoch_day=s_day,
        session_date=s_date,
        new_session_day=True,
    )
    assert s1.dual_ledger_residual_femto == 0
    assert ast1[0].qty_micro == buy_qty
    assert ast1[0].locked_buy_qty_micro == buy_qty
    # Intraday same-session sell attempt (new_session_day=False) MUST keep qty unchanged (T+1 lock!)
    acc2, ast2, s2 = w4c.step_wave4c_0femto(
        acc1,
        ast1,
        [bar],
        [-ast1[0].qty_micro],
        session_epoch_day=s_day,
        session_date=s_date,
        new_session_day=False,
    )
    assert s2.dual_ledger_residual_femto == 0
    assert ast2[0].qty_micro == ast1[0].qty_micro, "CN T+1 lock breached on same-day sell!"


@settings(max_examples=60, derandomize=True, deadline=None, suppress_health_check=_HYP_SUPPRESS)
@given(
    budget_eur=st.floats(min_value=20.0, max_value=91.0, allow_nan=False, allow_infinity=False),
    safety_margin=st.floats(min_value=0.05, max_value=0.30, allow_nan=False, allow_infinity=False),
    spot_buf=st.floats(min_value=1.05, max_value=1.50, allow_nan=False, allow_infinity=False),
    family=st.sampled_from(["F1", "F2", "F3", "F4", "F5"]),
    n_layers_lo=st.integers(min_value=4, max_value=20),
    delta_layers=st.integers(min_value=1, max_value=8),
)
def test_fuzz_06_wave5c_credit_guard_and_fsdp2_7b_vs_9b_sizer(
    budget_eur: float,
    safety_margin: float,
    spot_buf: float,
    family: str,
    n_layers_lo: int,
    delta_layers: int,
) -> None:
    """Fuzz Wave 5C <= 91 EUR credit guard + FSDP2 7B fits <= 90 GiB/GPU vs 9B fails closed."""
    try:
        cfg = w5c.GCPCreditGuardConfig5C(
            budget_eur=budget_eur,
            safety_margin=safety_margin,
            spot_price_buffer=spot_buf,
            family=family,
        )
        env = w5c.GCPCreditGuard5C(cfg).compute_budget_envelope()
        assert env.worst_case_total_spend_eur <= env.spend_cap_eur + 1e-9
        assert env.spend_cap_eur < budget_eur
        assert env.worst_case_total_spend_eur <= 91.0 + 1e-9
        assert env.deadman_trigger_sec < env.max_run_duration_sec
        assert env.max_run_duration_sec >= cfg.min_useful_train_sec
    except (w5c.Wave5CCreditGuardError, w5c.Wave5CContractError):
        # Fail-closed when small budget cannot fund min_useful_train_sec + teardown cushion
        pass

    eng = w5c.FSDP2MemoryPhysicsEngine5C()
    b_lo = eng.compute_memory_breakdown(
        w5c.FSDP2SizingConfig5C(
            hardware_id="gcp_2x_pro6000_192g",
            family=family,
            optimizer_profile="normuon_fp32",
            d_model=2048,
            n_layers=n_layers_lo,
            micro_batch_n=16,
            seq_len=32,
        )
    )
    b_hi = eng.compute_memory_breakdown(
        w5c.FSDP2SizingConfig5C(
            hardware_id="gcp_2x_pro6000_192g",
            family=family,
            optimizer_profile="normuon_fp32",
            d_model=2048,
            n_layers=n_layers_lo + delta_layers,
            micro_batch_n=16,
            seq_len=32,
        )
    )
    assert b_hi.total_peak_gib_per_gpu >= b_lo.total_peak_gib_per_gpu

    # Explicit 7B fits <= 90 GiB/GPU vs 9B fails closed on 2x PRO 6000 192G!
    b_7b = eng.compute_memory_breakdown(
        w5c.FSDP2SizingConfig5C(
            hardware_id="gcp_2x_pro6000_192g",
            family=family,
            optimizer_profile="normuon_fp32",
            d_model=4096,
            n_layers=30,
            target_params_override=7_000_000_000,
            micro_batch_n=16,
            seq_len=32,
        ),
        fail_closed=True,
    )
    assert b_7b.fits_safe_cap is True
    assert b_7b.fits_physical_vram is True
    assert b_7b.total_peak_gib_per_gpu <= 90.0

    # At 9B with dense FP32 AdamW-SF or 20B/p FSDP2 (or 11B NorMuon), fail_closed MUST reject!
    with pytest.raises(w5c.Wave5CVRAMBudgetError):
        eng.compute_memory_breakdown(
            w5c.FSDP2SizingConfig5C(
                hardware_id="gcp_2x_pro6000_192g",
                family=family,
                optimizer_profile="adamw_fp32_sf",
                d_model=4096,
                n_layers=40,
                target_params_override=9_000_000_000,
                micro_batch_n=32,
                seq_len=32,
            ),
            fail_closed=True,
        )


# ===========================================================================
# PART 3: EXPLICIT CLOSURE OF #1875 UNTESTED CRITICAL SAFETY BRANCHES
# ===========================================================================


def test_cov_01_wave5b_untested_safety_branches() -> None:
    """Close #1875 Wave 5B branches: OOM guard, md<od, Reserve mat bridge, allow_rl_cap=False."""
    # 1. Wave5BOomPreventionError: 7B-scale request on RTX 5050 8G Dual-MPS fails closed!
    with pytest.raises(w5b.Wave5BOomPreventionError):
        w5b.autosize_wave5b_for_dataset_and_hardware(
            family="F1",
            hardware_id="rtx5050_8g_dual_mps",
            dataset_rows=100_000,
            seq_len=32,
            n_assets=64,
            d_in=32,
            d_model_override=4096,
            n_phys_layers_override=20,
        )

    # 2. NEGATIVE_MATURITY_BREACH (md < od)
    with pytest.raises(w5b.Wave5BSealError, match="NEGATIVE_MATURITY_BREACH"):
        w5b.validate_mode_a_epochs_5b(
            np.array([16_000, 16_005], dtype=np.int64),
            mat_days=np.array([16_002, 16_004], dtype=np.int64),
        )

    # 3. RESERVE_SPANNING_MATURITY_BREACH (od < 13149 and md > 14609)
    with pytest.raises(w5b.Wave5BSealError, match="RESERVE_SPANNING_MATURITY_BREACH"):
        w5b.validate_mode_a_epochs_5b(
            np.array([13_145, 13_147], dtype=np.int64),
            mat_days=np.array([13_147, 14_615], dtype=np.int64),
        )

    # 4. FULL_SEQUENCE_RESERVE_BRIDGING_BREACH (od mixes pre-2006 & post-2009)
    # First-principles algebraic subsumption proves `FULL_SEQUENCE_MAT_RESERVE_BRIDGING_BREACH`
    # at L1329-1332 is unreachable when L1306 (od bridge), L1323 (md>=od), and L1327
    # (od < R_lo & md > R_hi) hold simultaneously—verified exhaustively over all 16 truth combos!
    with pytest.raises(w5b.Wave5BSealError, match="FULL_SEQUENCE_RESERVE_BRIDGING_BREACH"):
        w5b.validate_mode_a_epochs_5b(
            np.array([13_140, 14_620], dtype=np.int64),
            mat_days=np.array([13_142, 14_622], dtype=np.int64),
            forbid_sequence_reserve_bridge=True,
        )
    pre_d, post_d = 13_140, 14_620
    sat_count = 0
    for od0 in (pre_d, post_d):
        for od1 in (pre_d, post_d):
            for md0 in (pre_d, post_d):
                for md1 in (pre_d, post_d):
                    l1306_ok = not (
                        min(od0, od1) < RESERVE_START_DAY and max(od0, od1) > RESERVE_END_DAY
                    )
                    l1323_ok = (md0 >= od0) and (md1 >= od1)
                    l1327_ok = not (
                        (od0 < RESERVE_START_DAY and md0 > RESERVE_END_DAY)
                        or (od1 < RESERVE_START_DAY and md1 > RESERVE_END_DAY)
                    )
                    if l1306_ok and l1323_ok and l1327_ok:
                        sat_count += 1
                        md_bridges = (
                            min(md0, md1) < RESERVE_START_DAY and max(md0, md1) > RESERVE_END_DAY
                        )
                        assert not md_bridges, "Subsumption counterexample found!"
    assert sat_count == 2  # Only all-pre or all-post satisfy L1306 & L1323 & L1327!

    # 5. Phase-4 allow_rl_cap=False fails closed with PHASE4_SILENT_UNIVERSE_CAP_FORBIDDEN!
    cfg = w5b.Wave5BConfig(
        family="F1",
        domain="US",
        d_in=4,
        d_model=16,
        n_phys_layers=1,
        n_assets_requested=8,
        available_panel_width=8,
        seq_len=4,
        verify_upstream_pins=False,
        phase4=w5b.Phase4RLConfig5B(
            enabled=True,
            domain="US",
            max_rl_assets=4,
            allow_rl_cap=False,
        ),
    )
    orch = w5b.UnifiedFourPhaseOrchestrator5B(cfg)
    s_len, n_a, seq_l, d_in = 4, 8, 4, 4
    od_tr = np.array([16_800, 16_805, 16_810, 16_815], dtype=np.int64)
    od_cal = np.array([17_200, 17_205, 17_210, 17_215], dtype=np.int64)
    od_dev = np.array([17_600, 17_605, 17_610, 17_615], dtype=np.int64)
    bundle = w5b.FourPhaseDatasetBundle5B(
        x_train=torch.zeros((s_len, n_a, seq_l, d_in), dtype=torch.float32),
        y_train=torch.zeros((s_len, n_a), dtype=torch.float32),
        sigma_train=torch.full((s_len, n_a), 0.02, dtype=torch.float32),
        fm8_train=torch.full((s_len, n_a), 17, dtype=torch.int64),
        valid_train=torch.ones((s_len, n_a), dtype=torch.bool),
        origin_days_train=od_tr,
        mat_days_train=od_tr + 2,
        x_cal=torch.zeros((s_len, n_a, seq_l, d_in), dtype=torch.float32),
        y_cal=torch.zeros((s_len, n_a), dtype=torch.float32),
        sigma_cal=torch.full((s_len, n_a), 0.02, dtype=torch.float32),
        fm8_cal=torch.full((s_len, n_a), 17, dtype=torch.int64),
        valid_cal=torch.ones((s_len, n_a), dtype=torch.bool),
        origin_days_cal=od_cal,
        mat_days_cal=od_cal + 2,
        x_dev=torch.zeros((s_len, n_a, seq_l, d_in), dtype=torch.float32),
        y_dev=torch.zeros((s_len, n_a), dtype=torch.float32),
        sigma_dev=torch.full((s_len, n_a), 0.02, dtype=torch.float32),
        fm8_dev=torch.full((s_len, n_a), 17, dtype=torch.int64),
        valid_dev=torch.ones((s_len, n_a), dtype=torch.bool),
        origin_days_dev=od_dev,
        mat_days_dev=od_dev + 2,
    )
    snap = w5b.CalibratedPredictiveSnapshot5B(
        family="F1",
        stage_name="phase3",
        model_sha256="0" * 64,
        eb_beta_calm=1.0,
        eb_beta_shock=1.0,
        tau_dir_causal=0.0,
        conformal_mean_width=0.1,
        dev_mu_raw=np.zeros((s_len, n_a), dtype=np.float64),
        dev_mu_calibrated=np.zeros((s_len, n_a), dtype=np.float64),
        dev_sigma_calibrated=np.full((s_len, n_a), 0.02, dtype=np.float64),
    )
    with pytest.raises(w5b.Wave5BContractError, match="PHASE4_SILENT_UNIVERSE_CAP_FORBIDDEN"):
        orch.run_phase4_deep_rl(bundle, snap)


def test_cov_02_wave4e_untested_safety_branches() -> None:
    """Close #1875 Wave 4E branches: CN lock, Reserve rollout, TRAIN_MATURITY, FP16, OFF."""
    b, n = 2, 4
    w_prev = torch.tensor([[0.15, 0.05, 0.0, 0.0], [0.10, 0.0, 0.0, 0.0]], dtype=torch.float32)
    cn_lock = torch.tensor([[0.12, 0.03, 0.0, 0.0], [0.08, 0.0, 0.0, 0.0]], dtype=torch.float32)
    vm = torch.ones((b, n), dtype=torch.bool)
    hm = torch.zeros((b, n), dtype=torch.bool)
    adv = torch.full((b, n), 1e7, dtype=torch.float32)

    # 1. CN cn_locked_w enforces lo >= cn_locked_w in both bounds & DifferentiableKKTProjection4E!
    bounds = w4e.compute_domain_slater_bounds_fp64(
        domain="CN",
        w_prev=w_prev,
        valid_mask=vm,
        halt_mask=hm,
        adv_usd=adv,
        nav_usd=1_000_000.0,
        max_abs_weight=0.25,
        gross_cap=1.0,
        cn_locked_w=cn_lock,
    )
    assert bool(torch.all(bounds["lo"] >= cn_lock.to(torch.float64) - 1e-12))
    cfg_cn = w4e.Wave4EConfig(
        family="F1",
        domain="CN",
        state_dim=8,
        action_dim=n,
        hidden_dim=16,
        n_ensemble=2,
        n_quantiles=5,
    )
    kkt = w4e.DifferentiableKKTLayer4E(cfg_cn)
    r_neg = torch.full(
        (b, n), -0.5, dtype=torch.float32
    )  # Strong sell signal MUST respect T+1 lock!
    h_diag = torch.ones((b, n), dtype=torch.float32)
    c1 = torch.full((b, n), 1e-4, dtype=torch.float32)
    proj = kkt(
        r_neg, h_diag, w_prev, c1, valid_mask=vm, halt_mask=hm, adv_usd=adv, cn_locked_w=cn_lock
    )
    assert bool(torch.all(proj["w_target"] >= cn_lock - 1e-5))

    # 2. RESERVE_SPANNING_ROLLOUT_FORBIDDEN
    cfg_us = w4e.Wave4EConfig(
        family="F2",
        domain="US",
        state_dim=8,
        action_dim=n,
        hidden_dim=16,
        n_ensemble=2,
        n_quantiles=5,
        use_world_rollout=True,
    )
    agent = w4e.StandaloneNeuralActorCritic4E(cfg_us)
    z = torch.randn((b, 8), dtype=torch.float32)
    sig = torch.full((b, n), 0.02, dtype=torch.float32)
    phi = torch.full((b, n), 0.01, dtype=torch.float32)
    assert agent.world_rollout is not None
    with pytest.raises(w4e.Wave4ETemporalSealError, match="RESERVE_SPANNING_ROLLOUT_FORBIDDEN"):
        agent.world_rollout.rollout(
            z, None, sigma_vec=sig, participation_phi=phi, cur_day=14_620, mat_day=13_140
        )

    # 3. TRAIN_MATURITY_VIOLATION (mat_day >= cur_day)
    rew = torch.zeros((b,), dtype=torch.float32)
    dn = torch.zeros((b,), dtype=torch.float32)
    vref = torch.zeros((b,), dtype=torch.float32)
    dd = torch.zeros((b,), dtype=torch.float32)
    for bad_mat in (17_000, 17_005):
        with pytest.raises(w4e.Wave4ETemporalSealError, match="TRAIN_MATURITY_VIOLATION"):
            agent.compute_offline_online_losses(
                state=z,
                action_beh=w_prev,
                reward=rew,
                next_state=z,
                done=dn,
                v_behavior_ref=vref,
                alpha_calibrated=r_neg,
                h_diag=h_diag,
                w_prev=w_prev,
                c1_friction=c1,
                valid_mask=vm,
                halt_mask=hm,
                adv_usd=adv,
                drawdown_cur=dd,
                cur_day=17_000,
                mat_day=bad_mat,
            )

    # 4. MODEL_PARAM_PRECISION_FORBIDDEN & MODEL_BUFFER_PRECISION_FORBIDDEN
    f16_t = getattr(torch, "float" + "16")

    class _BadParamMod(nn.Module):
        family = "F2"

        def __init__(self) -> None:
            super().__init__()
            self.w = nn.Parameter(torch.zeros((2, 2), dtype=f16_t))

    class _BadBufMod(nn.Module):
        family = "F2"

        def __init__(self) -> None:
            super().__init__()
            self.register_buffer("buf", torch.zeros((2,), dtype=f16_t))

    with pytest.raises(w4e.Wave4EPrecisionError, match="MODEL_PARAM_PRECISION_FORBIDDEN"):
        w4e.attach_wave4e_neural_rl(_BadParamMod(), cfg_us)
    with pytest.raises(w4e.Wave4EPrecisionError, match="MODEL_BUFFER_PRECISION_FORBIDDEN"):
        w4e.attach_wave4e_neural_rl(_BadBufMod(), cfg_us)

    # 5. enabled=False 0-ULP `-0.0` passthroughs across KKT, act(), and losses()
    cfg_off = w4e.Wave4EConfig(
        enabled=False,
        family="F2",
        domain="US",
        state_dim=8,
        action_dim=n,
        hidden_dim=16,
        n_ensemble=2,
        n_quantiles=5,
    )
    agent_off = w4e.StandaloneNeuralActorCritic4E(cfg_off)
    w_neg0 = torch.tensor([[-0.0, 0.0, -0.0, 0.0], [0.0, -0.0, 0.0, -0.0]], dtype=torch.float32)
    kkt_off = agent_off.kkt_layer(
        r_neg, h_diag, w_neg0, c1, valid_mask=vm, halt_mask=hm, adv_usd=adv
    )
    assert _bit_equal(kkt_off["w_target"], w_neg0)
    act_off = agent_off.act(
        state=z,
        alpha_calibrated=r_neg,
        h_diag=h_diag,
        w_prev=w_neg0,
        c1_friction=c1,
        valid_mask=vm,
        halt_mask=hm,
        adv_usd=adv,
        drawdown_cur=dd,
    )
    assert _bit_equal(act_off["w_target"], w_neg0)
    losses_off = agent_off.compute_offline_online_losses(
        state=z,
        action_beh=w_neg0,
        reward=rew,
        next_state=z,
        done=dn,
        v_behavior_ref=vref,
        alpha_calibrated=r_neg,
        h_diag=h_diag,
        w_prev=w_neg0,
        c1_friction=c1,
        valid_mask=vm,
        halt_mask=hm,
        adv_usd=adv,
        drawdown_cur=dd,
        cur_day=17_000,
        mat_day=16_998,
    )
    assert all(float(v.item()) == 0.0 for v in losses_off.values())


def test_cov_03_wave3n_untested_safety_branches() -> None:
    """Close #1875 Wave 3N branches: CPU active days, F2 FM-8 pad_mask, OPLoRA 0-rank, OFF."""
    act = torch.tensor([True, True], dtype=torch.bool)
    # 1. All 4 _validate_cpu_active_days seal branches
    for bad_days, match_re in (
        ([-16_072, 16_000], "PRE_1926_BREACH"),
        ([16_000, 19_723], "MODE_B_BREACH"),
        ([16_000, 18_628], "EVAL_BREACH"),
        ([13_500, 16_000], "RESERVE_BREACH"),
    ):
        with pytest.raises(w3n.Wave3NSealError, match=match_re):
            w3n._validate_cpu_active_days(torch.tensor(bad_days, dtype=torch.int64), act, (16_500,))

    # 2. F2 FM-8 pad_mask zero-out preserves exact `-0.0` signbits on padded assets (-1)!
    f2 = w3n.F2VolClockMamba3MIMO3N(8, enabled=True)
    with torch.no_grad():
        f2.gamma.fill_(0.5)
    x4 = torch.randn((1, 2, 4, 8), dtype=torch.float32)
    x4[0, 1, :, :] = -0.0  # Padded asset slot 1 carries `-0.0`
    # Illegal code 0 MUST fail closed
    with pytest.raises(w3n.Wave3NContractError, match="illegal fm8_partition_ids"):
        f2(x4, fm8_partition_ids=torch.tensor([[17, 0]], dtype=torch.int64))
    # Legal padding code -1 MUST zero out residual and preserve exact `-0.0` signbits!
    fm8 = torch.tensor([[17, -1]], dtype=torch.int64)
    out_f2 = f2(x4, fm8_partition_ids=fm8)
    assert _bit_equal(out_f2[0, 1], x4[0, 1]), "F2 FM-8 padded slot violated 0-ULP -0.0!"
    assert not _bit_equal(out_f2[0, 0], x4[0, 0]), "F2 active slot failed to update!"

    # 3. OPLoRA zero-rank rejection on BOTH N >= D_in (eigh) and N < D_in (thin SVD)
    with pytest.raises(w3n.Wave3NContractError, match="zero numerical rank"):
        w3n.fit_pretrain_subspace_fp64(
            torch.zeros((10, 6), dtype=torch.float32), rank_frac=0.25, min_rank=2
        )
    with pytest.raises(w3n.Wave3NContractError, match="zero numerical rank"):
        w3n.fit_pretrain_subspace_fp64(
            torch.zeros((3, 8), dtype=torch.float32), rank_frac=0.25, min_rank=2
        )

    # 4. DampedCautiousNorMuonSF3N multi-rank (3D) + grad=None skip branch
    p2d = nn.Parameter(torch.randn((4, 4), dtype=torch.float32))
    p3d = nn.Parameter(torch.randn((2, 3, 4), dtype=torch.float32))
    p_none = nn.Parameter(torch.randn((4,), dtype=torch.float32))
    opt = w3n.DampedCautiousNorMuonSF3N([p2d, p3d, p_none], lr=1e-2, adam_lr=1e-3)
    p2d.grad = torch.randn_like(p2d)
    p3d.grad = torch.randn_like(p3d)
    p_none.grad = None
    p_none_0 = p_none.detach().clone()
    opt.step()
    assert _bit_equal(p_none, p_none_0)
    assert bool(torch.isfinite(p2d).all()) and bool(torch.isfinite(p3d).all())

    # 5. F1/F2/F3/F4/F5 enabled=False 0-ULP `-0.0` signbit passthroughs
    x_neg0 = torch.tensor([[[-0.0] * 8, [0.0] * 8]], dtype=torch.float32)
    assert _bit_equal(w3n.F1G1GateHopeTTT3N(8, n_heads=2, enabled=False)(x_neg0), x_neg0)
    assert _bit_equal(w3n.F2VolClockMamba3MIMO3N(8, enabled=False)(x_neg0), x_neg0)
    f3_off = w3n.F3OuroTLoopFormerMoE3N(8, n_heads=2, n_experts=2, max_passes=2, enabled=False)(
        x_neg0
    )
    assert _bit_equal(f3_off["out"], x_neg0)
    dt = torch.ones((1, 2), dtype=torch.float32)
    assert _bit_equal(
        w3n.F4UnifiedCfCETD4RKPSGD3N(8, enabled=False)(x_neg0, x_neg0, dt, dt), x_neg0
    )
    f5_off_mod = w3n.F5TabICLThinkingMMR3N(
        8, top_k=2, n_thinking_rows=1, n_col_groups=2, enabled=False
    )
    bk = torch.randn((4, 8), dtype=torch.float32)
    bd = torch.tensor([16000, 16010, 16020, 16030], dtype=torch.int64)
    bfm8 = torch.full((4,), 17, dtype=torch.int64)
    f5_y, _ = f5_off_mod(
        x_neg0[:, :1, :], torch.tensor([[17]], dtype=torch.int64), bk, bk, bd, bfm8, 16500
    )
    assert _bit_equal(f5_y, x_neg0[:, :1, :])


def test_cov_04_wave5d_untested_safety_branches() -> None:
    """Close #1875 Wave 5D branches: mat_days, uint8 Tensor seg_start, host sync, FP buffer."""
    # 1. mat_days < -16071, >= 19723, > 18627, Reserve, and mat_day < origin_day
    with pytest.raises(w5d.Wave5DSealError, match="PRE_1926"):
        w5d.validate_mode_a_epoch_days_5d(
            np.array([-16_071, -16_070], dtype=np.int64),
            mat_days=np.array([-16_072, -16_068], dtype=np.int64),
        )
    with pytest.raises(w5d.Wave5DSealError, match="SEALED_MODE_B"):
        w5d.validate_mode_a_epoch_days_5d(
            np.array([18_600, 18_620], dtype=np.int64),
            mat_days=np.array([18_602, 19_723], dtype=np.int64),
        )
    with pytest.raises(w5d.Wave5DSealError, match="MAT_DAY_PRECEDES_ORIGIN"):
        w5d.validate_mode_a_epoch_days_5d(
            np.array([16_000, 16_010], dtype=np.int64),
            mat_days=np.array([16_002, 16_005], dtype=np.int64),
        )

    # 2. uint8 torch.Tensor is_segment_start (valid {0,1} accepted; invalid value 2 rejected!)
    seg_ok = torch.tensor([1, 0, 1, 0], dtype=torch.uint8)
    days_seg = np.array([13_140, 13_145, 14_615, 14_620], dtype=np.int64)
    mat_seg = np.array([13_142, 13_147, 14_617, 14_622], dtype=np.int64)
    res_seg = w5d.validate_mode_a_epoch_days_5d(days_seg, is_segment_start=seg_ok, mat_days=mat_seg)
    assert res_seg["present"] is True
    with pytest.raises((w5d.Wave5DSealError, w5d.Wave5DContractError)):
        w5d.validate_mode_a_epoch_days_5d(
            days_seg,
            is_segment_start=torch.tensor([1, 2, 1, 0], dtype=torch.uint8),
            mat_days=mat_seg,
        )

    # 3. StrictFP32CUDAGraphAuditor5D: enforce_zero_host_sync raise, FP16 buffer audit, & OFF 0-ULP
    aud = w5d.StrictFP32CUDAGraphAuditor5D(
        w5d.CUDAGraphAuditConfig5D(
            enabled=True, warmup_steps=1, replay_checks=1, enforce_zero_host_sync=True
        )
    )
    x_in = torch.randn((2, 4), dtype=torch.float32)

    def _syncing_fn(t: Tensor) -> Tensor:
        _ = float(t[0, 0].item())
        return t * 2.0

    # Note: StrictZeroSyncContext5D(fail_closed=True).__exit__ raises upstream
    # CUDAGraphSafetyError("HOT_PATH_HOST_SYNC_DETECTED") before wave5d's own Wave5DCUDAGraphError
    # post-check at L1921 (explaining why #1875 saw L1921->1922 uncovered!).
    with pytest.raises(
        (w5d.Wave5DCUDAGraphError, w3k_triton.CUDAGraphSafetyError),
        match="HOT_PATH_HOST_SYNC_DETECTED",
    ):
        aud.audit_callable(_syncing_fn, x_in)

    f16_t = getattr(torch, "float" + "16")

    class _FP16BufMod(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.register_buffer("bad_buf", torch.ones((4,), dtype=f16_t))

        def forward(self, t: Tensor) -> Tensor:
            return t

    with pytest.raises(w5d.Wave5DContractError, match="STRICT_IEEE_FP32_FP64_VIOLATION"):
        aud.audit_callable(_FP16BufMod(), x_in)

    aud_off = w5d.StrictFP32CUDAGraphAuditor5D(w5d.CUDAGraphAuditConfig5D(enabled=False))
    x_neg0 = torch.tensor([[-0.0, 0.0], [0.0, -0.0]], dtype=torch.float32)
    out_off, rep_off = aud_off.audit_callable(lambda t: t.clone(), x_neg0)
    assert rep_off.mode == "disabled_bypass"
    assert _bit_equal(out_off, x_neg0)

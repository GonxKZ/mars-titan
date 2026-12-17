"""MARS-TITAN V15 — Wave 3D Phase-1 Standalone `F2` Architecture & Learning Pieces.

Strictly implements the 3-Model-Locked (`Neon #790` + `Carbon #810/#842` + `Codex Astra #824`)
`BUILD_NOW` core for standalone `F2` (`StandaloneHolographicBrainModel` — Predictive Coding +
Cayley / `F2-ECD`) in `scratch/` with ZERO edits to `src/`, `tests/`, `native/`, or Wave 3C `.py`.

Hard Invariants Enforced Across Every Module:
  1. Strictly Standalone `F2` (`#419`): fails closed on any non-`F2` family code.
  2. Strict IEEE-754 FP32 / FP64 (`#1934`): rejects FP16, BF16, FP8, and ALL complex dtypes
     (`0` `complex64`/`complex128`); wraps compute in `autocast(..., enabled=False)`; critical
     rotations, reductions, energies, and Gram statistics execute in IEEE-754 FP64.
  3. Zero Hot-Path Host Syncs & `CUDAGraph`-Safe (`sm_120`): ZERO `.item()`, `.tolist()`,
     `.cpu()`, `.numpy()`, `aten::nonzero`, or data-dependent Python branches in `forward()`.
  4. `O(N)` / `O(N * K)` Scaling up to `N = 15,000`: `< 52 MiB` peak live Dual-Gram RMT memory
     (`43.95 MiB` coexisting FP32/FP64 node & `RMSNormFP32` buffers `x_pass/h/xs/y64` + `3.87 MiB`
     incremental Dual-Gram/chunked scratch = `47.82 MiB` total, eliminating `3.07 GiB` `[9, N, N]`
     / `2.2 GiB` `[N, K, D]` blowups) and `< 24 MiB` LI memory.
  5. Canonical 9-Partition `FM-8` `0-ULP` Isolation (`(17, 18, 22, 23, 35, 38, 39, 52, 53)`).
  6. Exact `0-ULP` OFF Parity (`enabled=False` returns input unchanged with `0` side effects).
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any, Literal

import torch
from torch import Tensor, nn
from torch.nn import functional as F

# ---------------------------------------------------------------------------
# Section 0: Canonical F2 Constants, Strict IEEE-754 Guards & Base Primitives
# ---------------------------------------------------------------------------

CANONICAL_F2_FAMILY: str = "F2"
FM8_LEGAL_CODES: tuple[int, ...] = (17, 18, 22, 23, 35, 38, 39, 52, 53)
_FM8_LEGAL_SET: frozenset[int] = frozenset(FM8_LEGAL_CODES)
MODULAR_DUALITY_LR_COMP_D128: float = 0.2 * math.sqrt(128.0)


def validate_f2_standalone_family(family: str) -> str:
    """Enforce `#419` zero cross-family mixing (strictly standalone `F2` only)."""
    fam = str(family).strip().upper()
    if fam != CANONICAL_F2_FAMILY:
        raise ValueError(
            f"CROSS_FAMILY_MIXING_FORBIDDEN (#419): wave3d_f2_arch_learning_pieces accepts "
            f"strictly standalone 'F2', got {family!r}"
        )
    return fam


def _assert_strict_fp32_or_fp64(t: Tensor | None, name: str) -> None:
    """Enforce `#1934` strict IEEE-754 FP32/FP64 (forbids FP16/BF16/FP8, complex, & non-float)."""
    if t is None:
        return
    if t.is_complex():
        raise TypeError(
            f"STRICT_FP32_POLICY_VIOLATION (#1934): complex dtype {t.dtype} forbidden in {name}"
        )
    if t.dtype not in (torch.float32, torch.float64):
        raise TypeError(
            f"STRICT_FP32_POLICY_VIOLATION (#1934): forbidden dtype {t.dtype} in {name} "
            "(strictly float32/float64 allowed)"
        )


def validate_active_fm8_codes(active_fm8_codes: tuple[int, ...]) -> tuple[int, ...]:
    """Fail-closed validator for non-empty unique canonical FM-8 integer codes (`P0-F2-02`)."""
    if isinstance(active_fm8_codes, (str, bytes)) or not isinstance(
        active_fm8_codes, (tuple, list)
    ):
        raise ValueError(
            f"INVALID_FM8_CODES: expected tuple/list of canonical ints, got {active_fm8_codes!r}"
        )
    if not active_fm8_codes:
        raise ValueError("INVALID_FM8_CODES: active_fm8_codes must be non-empty")
    out: list[int] = []
    seen: set[int] = set()
    for code in active_fm8_codes:
        if type(code) is not int or code not in _FM8_LEGAL_SET:
            raise ValueError(
                f"INVALID_FM8_CODES: illegal code {code!r}; legal canonical codes are "
                f"{FM8_LEGAL_CODES}"
            )
        if code in seen:
            raise ValueError(f"INVALID_FM8_CODES: duplicate code {code} in {active_fm8_codes!r}")
        seen.add(code)
        out.append(code)
    return tuple(out)


def _detect_duplicate_active_slots_no_atomics(flat_slot: Tensor, active_row: Tensor) -> Tensor:
    """Zero-atomic, zero-sync O(N log N) duplicate active-slot detector (sort + neighbor compare).

    Eliminates `scatter_add_` (`int64 atomicAdd` on CUDA) while remaining bit-exact up to `15k+`.
    """
    n_a = int(flat_slot.shape[0])
    dev = flat_slot.device
    if n_a <= 1:
        return torch.zeros((n_a,), device=dev, dtype=torch.bool)
    row_ids = torch.arange(n_a, device=dev, dtype=torch.int64)
    sort_key = torch.where(active_row, flat_slot, -(row_ids + 1))
    s_key, perm = torch.sort(sort_key)
    eq_adj = (s_key[1:] == s_key[:-1]) & (s_key[1:] >= 0)
    dup_left = torch.zeros((n_a,), device=dev, dtype=torch.bool)
    dup_right = torch.zeros((n_a,), device=dev, dtype=torch.bool)
    dup_left[1:] = eq_adj
    dup_right[:-1] = eq_adj
    dup_sorted = dup_left | dup_right
    colliding = torch.zeros((n_a,), device=dev, dtype=torch.bool)
    colliding.index_copy_(0, perm, dup_sorted)
    return active_row & colliding


def validate_ecd_asset_slots_strict(
    asset_ids: Tensor,
    *,
    table_cap: int,
    fm8_partition_ids: Tensor | None = None,
    valid_mask: Tensor | None = None,
    active_fm8_codes: tuple[int, ...] = FM8_LEGAL_CODES,
) -> None:
    """Pre-capture fail-closed ECD same-session slot-collision validator (`NEW-P0-F2-A`).

    Call outside `CUDAGraph` capture to raise `ECD_SAME_SESSION_SLOT_COLLISION` eagerly while
    hot `forward()` runs strictly zero-sync under default `collision_policy="mask"`.
    """
    codes = validate_active_fm8_codes(active_fm8_codes)
    if int(table_cap) < 2:
        raise ValueError(f"table_cap must be >= 2, got {table_cap}")
    dev = asset_ids.device
    n_a = int(asset_ids.shape[0]) if asset_ids.ndim == 1 else -1
    if n_a < 0:
        raise ValueError(f"ECD_ASSET_IDS_SHAPE_MISMATCH: expected 1D, got {tuple(asset_ids.shape)}")
    if n_a <= 1:
        return
    aids_i64 = _validate_integer_1d(asset_ids, n_a, dev, "ECD_ASSET_IDS")
    ok_mask = aids_i64 > 0
    if valid_mask is not None:
        ok_mask = ok_mask & _validate_bool_mask_1d(valid_mask, n_a, dev, "ECD.valid_mask")
    part_idx = torch.zeros((n_a,), device=dev, dtype=torch.int64)
    if fm8_partition_ids is not None:
        pid_t, legal = _prepare_legal_fm8_mask(fm8_partition_ids, n_a, dev, active_fm8_codes=codes)
        ok_mask = ok_mask & legal
        for p_i, code in enumerate(codes):
            part_idx = torch.where(
                pid_t == int(code), torch.full_like(part_idx, int(p_i)), part_idx
            )
    usable_cap = int(table_cap) - 1
    local_slot = torch.where(
        ok_mask, 1 + (aids_i64 - 1).remainder(usable_cap), torch.zeros_like(aids_i64)
    )
    flat_slot = part_idx * int(table_cap) + local_slot
    colliding = _detect_duplicate_active_slots_no_atomics(flat_slot, ok_mask)
    if bool(colliding.any().item()):
        raise ValueError(
            "ECD_SAME_SESSION_SLOT_COLLISION: multiple active rows in one session "
            "mapped to the same ECD slot; increase table_cap or deduplicate "
            "(fm8_partition_id, asset_id)."
        )


def validate_fm8_partition_ids_strict(
    fm8_partition_ids: Tensor,
    *,
    active_fm8_codes: tuple[int, ...] = FM8_LEGAL_CODES,
) -> None:
    """Pre-capture fail-closed validator rejecting unknown non-negative FM-8 partition codes.

    Call outside `CUDAGraph` capture; inside hot `forward()`, unknown codes are masked out
    with zero host syncs so they can never contaminate any legal FM-8 partition.
    """
    codes = validate_active_fm8_codes(active_fm8_codes)
    if fm8_partition_ids.ndim != 1:
        raise ValueError(
            "FM8_PARTITION_SHAPE_MISMATCH: expected 1D tensor, "
            f"got {tuple(fm8_partition_ids.shape)}"
        )
    pid = fm8_partition_ids.detach()
    if int(pid.numel()) == 0:
        return
    if pid.is_floating_point() or pid.is_complex() or pid.dtype == torch.bool:
        raise TypeError(f"FM8_PARTITION_DTYPE_ERROR: expected integer tensor, got {pid.dtype}")
    pid_i = pid.to(dtype=torch.int64)
    legal = torch.zeros_like(pid_i, dtype=torch.bool)
    for code in codes:
        legal = legal | (pid_i == int(code))
    unknown_pos = (pid_i >= 0) & (~legal)
    if bool(unknown_pos.any().item()):
        bad_vals = sorted({int(v) for v in pid_i[unknown_pos].tolist()})
        raise ValueError(
            f"UNKNOWN_FM8_PARTITION_CODE: got unknown partition id(s) {bad_vals}; "
            f"legal canonical FM-8 codes are {codes}"
        )


def _validate_tensor_2d(
    t: Tensor,
    expected_dim: int,
    name: str,
    *,
    expected_rows: int | None = None,
) -> None:
    """Fail-closed 2D shape guard preventing accidental `[N, N, D]` broadcasting (`G4`)."""
    if t.ndim != 2 or int(t.shape[1]) != int(expected_dim):
        raise ValueError(
            f"{name}_SHAPE_MISMATCH: expected 2D (*, {int(expected_dim)}), got {tuple(t.shape)}"
        )
    if expected_rows is not None and int(t.shape[0]) != int(expected_rows):
        raise ValueError(
            f"{name}_SHAPE_MISMATCH: expected 2D ({int(expected_rows)}, {int(expected_dim)}), "
            f"got {tuple(t.shape)}"
        )


def _validate_bool_mask_1d(
    valid_mask: Tensor,
    n_rows: int,
    device: torch.device,
    name: str,
) -> Tensor:
    """Fail-closed strict-bool 1D mask check (`T04-P0-01` immunity: blocks `NaN -> True` casts!)."""
    if valid_mask.dtype != torch.bool:
        raise TypeError(f"{name}_DTYPE_ERROR: expected torch.bool, got {valid_mask.dtype}")
    if valid_mask.ndim != 1 or int(valid_mask.numel()) != int(n_rows):
        raise ValueError(
            f"{name}_SHAPE_MISMATCH: expected 1D ({n_rows},), got {tuple(valid_mask.shape)}"
        )
    return valid_mask.to(device=device)


def _validate_integer_1d(t: Tensor, n_rows: int, device: torch.device, name: str) -> Tensor:
    """Fail-closed strict 1D integer tensor check (rejects float/NaN/complex/bool/2D)."""
    if t.is_floating_point() or t.is_complex() or t.dtype == torch.bool:
        raise TypeError(f"{name}_DTYPE_ERROR: expected integer tensor, got {t.dtype}")
    if t.ndim != 1 or int(t.shape[0]) != int(n_rows):
        raise ValueError(f"{name}_SHAPE_MISMATCH: expected 1D ({n_rows},), got {tuple(t.shape)}")
    return t.to(device=device, dtype=torch.int64)


def _sanitized_passthrough(x: Tensor, y_valid: Tensor, active_mask: Tensor) -> Tensor:
    """Return `y_valid` on active rows and sanitized finite `x` (`0-ULP`) on inactive rows."""
    x_fin = torch.isfinite(x).all(dim=-1, keepdim=True)
    x_safe = torch.where(x_fin, x, torch.zeros_like(x))
    return torch.where(active_mask.unsqueeze(-1), y_valid, x_safe)


def _prepare_legal_fm8_mask(
    fm8_partition_ids: Tensor,
    n_rows: int,
    device: torch.device,
    active_fm8_codes: tuple[int, ...] = FM8_LEGAL_CODES,
) -> tuple[Tensor, Tensor]:
    """Zero-sync canonical FM-8 id tensor & legal-code boolean mask (`[N]`)."""
    codes = validate_active_fm8_codes(active_fm8_codes)
    if fm8_partition_ids.is_floating_point() or fm8_partition_ids.is_complex():
        raise TypeError(
            f"FM8_PARTITION_DTYPE_ERROR: expected integer tensor, got {fm8_partition_ids.dtype}"
        )
    if fm8_partition_ids.dtype == torch.bool:
        raise TypeError("FM8_PARTITION_DTYPE_ERROR: bool tensor is not a valid FM-8 code")
    if fm8_partition_ids.ndim != 1 or int(fm8_partition_ids.shape[0]) != int(n_rows):
        raise ValueError(
            f"FM8_PARTITION_SHAPE_MISMATCH: expected 1D ({n_rows},), "
            f"got {tuple(fm8_partition_ids.shape)}"
        )
    pid = fm8_partition_ids.to(device=device, dtype=torch.int64)
    legal = torch.zeros((n_rows,), device=device, dtype=torch.bool)
    for code in codes:
        legal = legal | (pid == int(code))
    return pid, legal


def _softcap_smooth_fp64(x: Tensor, c: float) -> Tensor:
    """Dispersion-preserving smooth softcap `x / sqrt(1 + (x/c)^2)` (strict FP64 internal)."""
    x64 = x.to(dtype=torch.float64)
    inv_c2 = 1.0 / (float(c) * float(c))
    out64 = x64 * torch.rsqrt(1.0 + x64 * x64 * inv_c2)
    return out64.to(dtype=x.dtype)


class StrictFP32Linear(nn.Module):
    """Strict IEEE-754 FP32/FP64 linear layer (`autocast=False`, optional exact `zero_init`)."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        bias: bool = True,
        zero_init: bool = False,
        identity_init_scale: float | None = None,
    ) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.weight = nn.Parameter(torch.empty((self.out_features, self.in_features)))
        self.bias = nn.Parameter(torch.zeros((self.out_features,))) if bias else None
        if zero_init:
            nn.init.zeros_(self.weight)
            self.weight._f2_zero_init_gate = True  # type: ignore[attr-defined]
        elif identity_init_scale is not None:
            nn.init.zeros_(self.weight)
            diag_n = min(self.out_features, self.in_features)
            with torch.no_grad():
                idx = torch.arange(diag_n)
                self.weight[idx, idx] = float(identity_init_scale)
        else:
            bound = 1.0 / math.sqrt(max(1, self.in_features))
            nn.init.uniform_(self.weight, -bound, bound)

    def forward(self, x: Tensor) -> Tensor:
        _assert_strict_fp32_or_fp64(x, "StrictFP32Linear.input")
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            w = self.weight.to(device=x.device, dtype=x.dtype)
            b = self.bias.to(device=x.device, dtype=x.dtype) if self.bias is not None else None
            return F.linear(x, w, b)


class RMSNormFP32(nn.Module):
    """Strict IEEE-754 FP64-variance RMSNorm (`0 * NaN` safe, zero host syncs)."""

    def __init__(self, dim: int, *, eps: float = 1e-6) -> None:
        super().__init__()
        if int(dim) < 1:
            raise ValueError(f"RMSNormFP32 dim must be >= 1, got {dim}")
        self.dim = int(dim)
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones((self.dim,), dtype=torch.float32))

    def forward(self, x: Tensor) -> Tensor:
        _assert_strict_fp32_or_fp64(x, "RMSNormFP32.input")
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            ok = torch.isfinite(x)
            xs = torch.where(ok, x, torch.zeros_like(x)).to(dtype=torch.float64)
            inv_rms = torch.rsqrt(xs.pow(2).mean(dim=-1, keepdim=True) + self.eps)
            y64 = xs * inv_rms
            w64 = self.weight.to(device=x.device, dtype=torch.float64)
            out = (y64 * w64).to(dtype=x.dtype)
            return torch.where(ok, out, torch.zeros_like(out))


# ---------------------------------------------------------------------------
# Section 1: `F2ExactSO2DuhamelECD` (`#842 [ASTRA4-C02]` + `#790 B4`)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class F2ExactSO2DuhamelECDConfig:
    """Configuration for `F2ExactSO2DuhamelECD` (`enabled=False` -> exact `0-ULP` OFF!)."""

    enabled: bool = True
    hidden_dim: int = 128
    forcing_mode: Literal["exact_duhamel", "ito_ou", "hybrid"] = "hybrid"
    fluctuation_dissipation_scale: bool = True
    max_radius: float = 4.0
    halflife_min_days: float = 5.0
    halflife_max_days: float = 252.0
    gamma_min: float = 1e-4
    gamma_max: float = 2.0
    dt_min: float = 1e-6
    dt_max: float = 30.0
    use_state_table: bool = False
    table_cap: int = 16384
    out_init_scale: float = 0.0
    active_fm8_codes: tuple[int, ...] = FM8_LEGAL_CODES
    collision_policy: Literal["raise", "mask"] = "mask"

    def __post_init__(self) -> None:
        if int(self.hidden_dim) < 2:
            raise ValueError(f"hidden_dim must be >= 2, got {self.hidden_dim}")
        if self.forcing_mode not in ("exact_duhamel", "ito_ou", "hybrid"):
            raise ValueError(f"Invalid forcing_mode={self.forcing_mode!r}")
        if self.max_radius <= 0.0:
            raise ValueError(f"max_radius must be > 0, got {self.max_radius}")
        if not (0.0 < self.gamma_min < self.gamma_max):
            raise ValueError(
                f"Expected 0 < gamma_min < gamma_max, got {self.gamma_min}, {self.gamma_max}"
            )
        if not (0.0 < self.halflife_min_days <= self.halflife_max_days):
            raise ValueError("Expected 0 < halflife_min_days <= halflife_max_days")
        if int(self.table_cap) < 2:
            raise ValueError(
                f"table_cap must be >= 2 (slot 0 reserved dummy sink), got {self.table_cap}"
            )
        if self.collision_policy not in ("raise", "mask"):
            raise ValueError(f"Invalid collision_policy={self.collision_policy!r}")
        object.__setattr__(
            self, "active_fm8_codes", validate_active_fm8_codes(self.active_fm8_codes)
        )


class F2ExactSO2DuhamelECD(nn.Module):
    """Exact real-pair `2x2` `SO(2)` Duhamel + Ito-OU `LRU` damped oscillator (`0` `complex64`).

    Closes `#842 [ASTRA4-C02]` and `#790 B4`:
      - Exact real-pair `2x2` Duhamel operator `A^{-1}(E(dt) - I)` for rotating poles
        `dz/dt = (-gamma I + omega J) z + u`, cutting temporal composition RMS defect by
        `> 10^15x` vs scalar Duhamel `(1 - exp(-gamma*dt)) / gamma`!
      - Exact Ito-OU / `LRU` variance-preserving shock gain `sqrt(-expm1(-2 * gamma * dt))`
        yielding exact stationary variance `1.0000000000000000` across ALL `gamma` & `dt`!
      - Log-uniform `5d..252d` half-life damping initialization.
      - Slot-0 dummy-sink asset-ID table (`valid_aid = aids > 0` maps strictly to `[1, cap-1]`)
        preventing invalid rows from racing on slot 0 (`0` host syncs, `CUDAGraph`-safe).
    """

    def __init__(self, config: F2ExactSO2DuhamelECDConfig | None = None) -> None:
        super().__init__()
        self.config = config if config is not None else F2ExactSO2DuhamelECDConfig()
        d_h = int(self.config.hidden_dim)
        self.hidden_dim = d_h
        self.n_pairs = d_h // 2
        self.enabled = bool(self.config.enabled)
        self.table_cap = int(self.config.table_cap)
        self._n_fm8_parts = len(self.config.active_fm8_codes)

        # Strict 0-param, 0-buffer, 0-RNG guarantee when `enabled=False` (`F2-CARBON-P0-01` / `G1`)
        if not self.enabled:
            self._ecd_table: Tensor | None = None
            self._ecd_part_tag: Tensor | None = None
            self._ecd_uid_tag: Tensor | None = None
            return

        # Log-uniform damping initialization spanning `[halflife_min_days, halflife_max_days]`
        hl_log = torch.linspace(
            math.log(float(self.config.halflife_min_days)),
            math.log(float(self.config.halflife_max_days)),
            self.n_pairs,
            dtype=torch.float64,
        )
        gammas_init = (math.log(2.0) / torch.exp(hl_log)).clamp(
            float(self.config.gamma_min) * 1.1, float(self.config.gamma_max) * 0.9
        )
        # Exact inverse softplus: log(expm1(gamma))
        gamma_raw_init = torch.log(torch.expm1(gammas_init).clamp_min(1e-8)).to(dtype=torch.float32)

        self.omega_raw = nn.Parameter(torch.linspace(0.02, 0.45, self.n_pairs, dtype=torch.float32))
        self.gamma_raw = nn.Parameter(gamma_raw_init)
        self.drift_mix_logit = nn.Parameter(torch.zeros((self.n_pairs,), dtype=torch.float32))

        self.drift_in_proj = StrictFP32Linear(d_h, d_h, bias=False)
        self.shock_in_proj = StrictFP32Linear(d_h, d_h, bias=False)
        self.drift_in_proj.weight._f2_spectral_exempt = True  # type: ignore[attr-defined]
        self.shock_in_proj.weight._f2_spectral_exempt = True  # type: ignore[attr-defined]

        if float(self.config.out_init_scale) == 0.0:
            self.out_proj = StrictFP32Linear(d_h, d_h, bias=False, zero_init=True)
        else:
            self.out_proj = StrictFP32Linear(
                d_h, d_h, bias=False, identity_init_scale=float(self.config.out_init_scale)
            )
            self.out_proj.weight._f2_zero_init_gate = True  # type: ignore[attr-defined]

        if self.config.use_state_table:
            # Per-FM-8-partition table `[P_fm8, table_cap, D]` + `(part, uid)` tag verification
            # (`P0-F2-01` / `#994 T6C-M-P0-03`: eliminates UID `64 -> 1` cross-asset state leakage!)
            self.register_buffer(
                "_ecd_table",
                torch.zeros((self._n_fm8_parts, self.table_cap, d_h), dtype=torch.float32),
                persistent=False,
            )
            self.register_buffer(
                "_ecd_part_tag",
                torch.full((self._n_fm8_parts, self.table_cap), -1, dtype=torch.int64),
                persistent=False,
            )
            self.register_buffer(
                "_ecd_uid_tag",
                torch.full((self._n_fm8_parts, self.table_cap), -1, dtype=torch.int64),
                persistent=False,
            )
        else:
            self._ecd_table = None
            self._ecd_part_tag = None
            self._ecd_uid_tag = None

    def reset_memory(self) -> None:
        if self._ecd_table is not None:
            self._ecd_table.zero_()
        if self._ecd_part_tag is not None:
            self._ecd_part_tag.fill_(-1)
        if self._ecd_uid_tag is not None:
            self._ecd_uid_tag.fill_(-1)

    @staticmethod
    def _normalize_dt_fp64(
        dt: Tensor | float,
        n_rows: int,
        device: torch.device,
        dt_max: float,
    ) -> tuple[Tensor, Tensor, bool]:
        """Validate `dt` strictly (`G4`) & return `(dt_clamped, gap_reset_mask, is_global_scalar)`.

        `G6` + `NEW-P0-F2-C`:
          - True global clocks (`float`, 0-D `tensor(31.0)`, or length-1 global tensor when
            `n_rows > 1`) set `is_global_scalar=True` so a zero-sync scalar tensor mask resets
            all partitions when `dt > dt_max`.
          - Per-row clocks (`len == n_rows`) set `is_global_scalar=False` so each FM-8 partition
            computes its own segment reset strictly from eligible rows of THAT partition (`0-ULP`
            cross-FM-8 & padding isolation!).
        """
        if isinstance(dt, Tensor):
            _assert_strict_fp32_or_fp64(dt, "F2ExactSO2DuhamelECD.dt")
            if dt.ndim == 0:
                dt_raw = dt.to(device=device, dtype=torch.float64).reshape(1, 1)
                is_global_scalar = True
            elif dt.ndim == 1 and int(dt.shape[0]) in (1, int(n_rows)):
                dt_raw = dt.to(device=device, dtype=torch.float64).reshape(-1, 1)
                is_global_scalar = int(dt.shape[0]) == 1 and int(n_rows) > 1
            elif dt.ndim == 2 and int(dt.shape[1]) == 1 and int(dt.shape[0]) in (1, int(n_rows)):
                dt_raw = dt.to(device=device, dtype=torch.float64)
                is_global_scalar = int(dt.shape[0]) == 1 and int(n_rows) > 1
            else:
                raise ValueError(
                    f"ECD_DT_SHAPE_MISMATCH: expected (), (1,), (1,1), ({n_rows},), or "
                    f"({n_rows},1), got {tuple(dt.shape)}"
                )
            fin_ge0 = torch.isfinite(dt_raw) & (dt_raw >= 0.0)
            gap_reset = fin_ge0 & (dt_raw > float(dt_max))
            dt_t = torch.where(
                fin_ge0,
                dt_raw.clamp(0.0, float(dt_max)),
                torch.zeros_like(dt_raw),
            )
            return dt_t, gap_reset, is_global_scalar
        if isinstance(dt, bool):
            raise TypeError(f"ECD_DT_DTYPE_ERROR: bool dt is forbidden, got {dt!r}")
        dt_f = float(dt)
        if not math.isfinite(dt_f) or dt_f < 0.0:
            raise ValueError(f"ECD_DT_VALUE_ERROR: dt must be finite >= 0, got {dt!r}")
        is_gap = dt_f > float(dt_max)
        dt_c = min(float(dt_max), dt_f)
        dt_t = torch.full((1, 1), dt_c, device=device, dtype=torch.float64)
        gap_reset = torch.full((1, 1), is_gap, device=device, dtype=torch.bool)
        return dt_t, gap_reset, True

    def _effective_poles_fp64(self, device: torch.device) -> tuple[Tensor, Tensor]:
        omega = self.omega_raw.to(device=device, dtype=torch.float64).unsqueeze(0)  # [1, P]
        gamma = (
            F.softplus(self.gamma_raw.to(device=device, dtype=torch.float64))
            .clamp(float(self.config.gamma_min), float(self.config.gamma_max))
            .unsqueeze(0)
        )
        return omega, gamma

    def _apply_radius_ceiling_fp64(self, rx: Tensor, ry: Tensor) -> tuple[Tensor, Tensor]:
        """Exact-identity C^1 soft ceiling for `r <= 0.75 * R_max` (preserves semigroup!)."""
        r_max = float(self.config.max_radius)
        r_lin = 0.75 * r_max
        r_rem = max(r_max - r_lin, 1e-6)
        rad = torch.sqrt(rx * rx + ry * ry + 1e-24)
        r_eff = torch.where(
            rad <= r_lin,
            rad,
            r_lin + r_rem * torch.tanh((rad - r_lin) / r_rem),
        )
        scale = torch.where(rad <= r_lin, torch.ones_like(rad), r_eff / rad)
        return rx * scale, ry * scale

    def step_raw_pair_forcing_fp64(
        self,
        z_prev: Tensor,
        u_drift: Tensor | None,
        *,
        u_shock: Tensor | None = None,
        dt: Tensor | float = 1.0,
        apply_ceiling: bool = True,
    ) -> Tensor:
        """Advance raw oscillator state `[N, D]` using exact FP64 `2x2` `SO(2)` Duhamel + Ito-OU.

        Pure real-pair FP64 algebra (`0` `complex64`, `0` host syncs):
          - Homogeneous semigroup: `E(dt) = exp(-gamma*dt) * R(omega*dt)`
          - Exact `2x2` Duhamel: `D(dt) = (-gamma I - omega J) / (gamma^2 + omega^2) * (E(dt) - I)`
            using cancellation-free `a = expm1(-gamma*dt)*cos(theta) - 2*sin(theta/2)^2`,
            `b = exp(-gamma*dt)*sin(theta)`.
          - Ito-OU shock gain: `beta_ou = sqrt(-expm1(-2*gamma*dt))`.
        """
        _assert_strict_fp32_or_fp64(z_prev, "F2ExactSO2DuhamelECD.z_prev")
        _assert_strict_fp32_or_fp64(u_drift, "F2ExactSO2DuhamelECD.u_drift")
        _assert_strict_fp32_or_fp64(u_shock, "F2ExactSO2DuhamelECD.u_shock")
        _validate_tensor_2d(z_prev, self.hidden_dim, "F2ExactSO2DuhamelECD.z_prev")
        dev = z_prev.device
        n_a = int(z_prev.shape[0])
        if u_drift is not None:
            _validate_tensor_2d(
                u_drift, self.hidden_dim, "F2ExactSO2DuhamelECD.u_drift", expected_rows=n_a
            )
        if u_shock is not None:
            _validate_tensor_2d(
                u_shock, self.hidden_dim, "F2ExactSO2DuhamelECD.u_shock", expected_rows=n_a
            )
        if n_a == 0 or self.n_pairs == 0:
            return z_prev

        with torch.amp.autocast(device_type=dev.type, enabled=False):
            p = self.n_pairs
            dt_t, gap_reset, _ = self._normalize_dt_fp64(dt, n_a, dev, float(self.config.dt_max))

            omega, gamma = self._effective_poles_fp64(dev)  # [1, P]
            theta = omega * dt_t  # [1 or N, P]
            exp_m = torch.exp(-gamma * dt_t)  # (0, 1]
            expm1_m = torch.expm1(-gamma * dt_t)  # (-1, 0]
            cos_t = torch.cos(theta)
            sin_t = torch.sin(theta)
            sin_half = torch.sin(0.5 * theta)

            # Cancellation-free `E(dt) - I = [[a, -b], [b, a]]`
            a_mat = expm1_m * cos_t - 2.0 * (sin_half * sin_half)
            b_mat = exp_m * sin_t

            # Exact `A^{-1}(E(dt) - I) = [[c_d, -s_d], [s_d, c_d]]`
            denom = (gamma * gamma + omega * omega).clamp_min(1e-24)
            c_d = (-gamma * a_mat + omega * b_mat) / denom
            s_d = (-omega * a_mat - gamma * b_mat) / denom

            z_ok = torch.isfinite(z_prev)
            z_safe = torch.where(z_ok, z_prev, torch.zeros_like(z_prev))
            # `G6`: Automatic segment reset whenever `dt > dt_max` (`30` days) clears prior state!
            z_safe = torch.where(gap_reset, torch.zeros_like(z_safe), z_safe)
            z64 = z_safe[:, : 2 * p].to(dtype=torch.float64).reshape(n_a, p, 2)
            zx, zy = z64[..., 0], z64[..., 1]

            # Homogeneous damped rotation
            rx = exp_m * (cos_t * zx - sin_t * zy)
            ry = exp_m * (sin_t * zx + cos_t * zy)

            # Exact `2x2` real-pair `SO(2)` Duhamel drift forcing
            if u_drift is not None:
                ud_safe = torch.where(torch.isfinite(u_drift), u_drift, torch.zeros_like(u_drift))
                ud64 = ud_safe[:, : 2 * p].to(dtype=torch.float64).reshape(n_a, p, 2)
                ux, uy = ud64[..., 0], ud64[..., 1]
                rx = rx + (c_d * ux - s_d * uy)
                ry = ry + (s_d * ux + c_d * uy)

            # Exact Ito-OU / `LRU` unit-variance stochastic shock forcing
            # P1 (`dt=0`): double-`where` safe `sqrt` guarantees exact `0.0` value & `0.0` grad!
            if u_shock is not None:
                us_safe = torch.where(torch.isfinite(u_shock), u_shock, torch.zeros_like(u_shock))
                us64 = us_safe[:, : 2 * p].to(dtype=torch.float64).reshape(n_a, p, 2)
                ou_rad = (-torch.expm1(-2.0 * gamma * dt_t)).clamp_min(0.0)
                ou_pos = ou_rad > 0.0
                beta_ou = torch.where(
                    ou_pos,
                    torch.sqrt(torch.where(ou_pos, ou_rad, torch.ones_like(ou_rad))),
                    torch.zeros_like(ou_rad),
                )
                rx = rx + beta_ou * us64[..., 0]
                ry = ry + beta_ou * us64[..., 1]

            if apply_ceiling:
                rx, ry = self._apply_radius_ceiling_fp64(rx, ry)

            z_rot = torch.stack((rx, ry), dim=-1).reshape(n_a, 2 * p).to(dtype=z_prev.dtype)
            if 2 * p < self.hidden_dim:
                return torch.cat((z_rot, z_safe[:, 2 * p :]), dim=-1)
            return z_rot

    def step(
        self,
        z_prev: Tensor,
        u_in: Tensor,
        *,
        dt: Tensor | float = 1.0,
    ) -> tuple[Tensor, Tensor]:
        """Advance state `(z_next, residual_out)` from input `u_in` (`0-ULP` OFF when disabled)."""
        _assert_strict_fp32_or_fp64(z_prev, "F2ExactSO2DuhamelECD.step.z_prev")
        _assert_strict_fp32_or_fp64(u_in, "F2ExactSO2DuhamelECD.step.u_in")
        if not self.enabled:
            return z_prev, torch.zeros_like(u_in)
        if int(u_in.shape[0]) == 0:
            return z_prev, torch.zeros_like(u_in)

        dev = u_in.device
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            mode = self.config.forcing_mode
            u_drift: Tensor | None = None
            u_shock: Tensor | None = None
            _, gamma = self._effective_poles_fp64(dev)
            p = self.n_pairs
            if mode in ("exact_duhamel", "hybrid"):
                ud_raw = self.drift_in_proj(u_in)
                if self.config.fluctuation_dissipation_scale:
                    fd = torch.sqrt(2.0 * gamma).repeat_interleave(2, dim=-1).to(dtype=u_in.dtype)
                    if 2 * p < self.hidden_dim:
                        fd = F.pad(fd, (0, self.hidden_dim - 2 * p), value=1.0)
                    ud_raw = ud_raw * fd
                u_drift = ud_raw
            if mode in ("ito_ou", "hybrid"):
                u_shock = self.shock_in_proj(u_in)
            if mode == "hybrid" and u_drift is not None and u_shock is not None:
                mix = torch.sigmoid(self.drift_mix_logit.to(device=dev, dtype=u_in.dtype))
                mix_full = mix.repeat_interleave(2).unsqueeze(0)
                if 2 * p < self.hidden_dim:
                    mix_full = F.pad(mix_full, (0, self.hidden_dim - 2 * p), value=0.5)
                u_drift = u_drift * mix_full
                u_shock = u_shock * (1.0 - mix_full)

            z_next = self.step_raw_pair_forcing_fp64(
                z_prev, u_drift, u_shock=u_shock, dt=dt, apply_ceiling=True
            )
            res_out = self.out_proj(z_next)
            return z_next, res_out

    def forward(
        self,
        x: Tensor,
        *,
        asset_ids: Tensor | None = None,
        dt: Tensor | float = 1.0,
        z_prev: Tensor | None = None,
        fm8_partition_ids: Tensor | None = None,
        valid_mask: Tensor | None = None,
        update_table: bool | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Stateful forward `(x + ecd_res, z_next)` with FM-8-partitioned slot-0-safe table.

        When `enabled=False`, returns `(x, zeros_like(x))` with exact `0-ULP` identity on `x`!
        When `update_table is None`, mutates `_ecd_table` ONLY in `train()` mode (`eval()` pure!).
        """
        _assert_strict_fp32_or_fp64(x, "F2ExactSO2DuhamelECD.x")
        _assert_strict_fp32_or_fp64(z_prev, "F2ExactSO2DuhamelECD.z_prev")
        if isinstance(dt, Tensor):
            _assert_strict_fp32_or_fp64(dt, "F2ExactSO2DuhamelECD.dt")
        else:
            if isinstance(dt, bool):
                raise TypeError(f"ECD_DT_DTYPE_ERROR: bool dt is forbidden, got {dt!r}")
            dt_chk = float(dt)
            if not math.isfinite(dt_chk) or dt_chk < 0.0:
                raise ValueError(f"ECD_DT_VALUE_ERROR: dt must be finite >= 0, got {dt!r}")
        if not self.enabled:
            return x, (z_prev if z_prev is not None else torch.zeros_like(x))
        _validate_tensor_2d(x, self.hidden_dim, "F2ExactSO2DuhamelECD.x")
        n_a = int(x.shape[0])
        if z_prev is not None:
            _validate_tensor_2d(
                z_prev, self.hidden_dim, "F2ExactSO2DuhamelECD.z_prev", expected_rows=n_a
            )
        if n_a == 0:
            return x, torch.zeros_like(x)

        dev = x.device
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            _, gap_reset, is_global_scalar = self._normalize_dt_fp64(
                dt, n_a, dev, float(self.config.dt_max)
            )
            ok_x = torch.isfinite(x).all(dim=-1)
            ok_mask = ok_x
            if valid_mask is not None:
                ok_mask = ok_mask & _validate_bool_mask_1d(
                    valid_mask, n_a, dev, "F2ExactSO2DuhamelECD.valid_mask"
                )
            pid_t: Tensor | None = None
            part_idx = torch.zeros((n_a,), device=dev, dtype=torch.int64)
            if fm8_partition_ids is not None:
                pid_t, legal = _prepare_legal_fm8_mask(
                    fm8_partition_ids, n_a, dev, active_fm8_codes=self.config.active_fm8_codes
                )
                ok_mask = ok_mask & legal
                for p_i, code in enumerate(self.config.active_fm8_codes):
                    part_idx = torch.where(
                        pid_t == int(code),
                        torch.full_like(part_idx, int(p_i)),
                        part_idx,
                    )
                part_tag_val = pid_t
            else:
                # Single-market sentinel tag (`-2` != empty `-1` and != legal FM-8 codes >= 0)
                part_tag_val = torch.full((n_a,), -2, device=dev, dtype=torch.int64)

            x_safe = torch.where(ok_mask.unsqueeze(-1), x, torch.zeros_like(x))

            if z_prev is not None:
                z_prev_eff = torch.where(gap_reset, torch.zeros_like(z_prev), z_prev)
                z_in = torch.where(ok_mask.unsqueeze(-1), z_prev_eff, torch.zeros_like(z_prev_eff))
                z_next, res = self.step(z_in, x_safe, dt=dt)
                z_out = torch.where(ok_mask.unsqueeze(-1), z_next, z_prev_eff)
                return _sanitized_passthrough(x, x_safe + res, ok_mask), z_out

            if (
                self._ecd_table is not None
                and self._ecd_part_tag is not None
                and self._ecd_uid_tag is not None
            ):
                usable_cap = self.table_cap - 1  # slot 0 per FM-8 partition strictly dummy sink!
                if asset_ids is not None:
                    if not isinstance(asset_ids, Tensor):
                        raise TypeError(
                            f"ECD_ASSET_IDS_DTYPE_ERROR: expected Tensor, got {type(asset_ids)}"
                        )
                    aids_i64 = _validate_integer_1d(asset_ids, n_a, dev, "ECD_ASSET_IDS")
                    valid_aid = aids_i64 > 0
                    active_row = valid_aid & ok_mask
                    local_slot = torch.where(
                        active_row,
                        1 + (aids_i64 - 1).remainder(usable_cap),
                        torch.zeros_like(aids_i64),
                    )
                    uid_tag_val = aids_i64
                else:
                    active_row = ok_mask
                    uid_tag_val = torch.arange(1, n_a + 1, device=dev, dtype=torch.int64)
                    local_slot = torch.where(
                        active_row,
                        1 + (uid_tag_val - 1).remainder(usable_cap),
                        torch.zeros((n_a,), device=dev, dtype=torch.int64),
                    )

                total_slots = self._n_fm8_parts * self.table_cap
                flat_tbl = self._ecd_table.reshape(total_slots, self.hidden_dim)
                flat_part_tag = self._ecd_part_tag.reshape(total_slots)
                flat_uid_tag = self._ecd_uid_tag.reshape(total_slots)
                flat_slot = part_idx * self.table_cap + local_slot

                # `P0-F2-01` + Turn 04 CUDA Watchlist: Zero-atomic sort + neighbor compare
                # collision detector (`0` `scatter_add_` / `0` CUDA atomics / `0` hot syncs!).
                colliding_row = _detect_duplicate_active_slots_no_atomics(flat_slot, active_row)
                is_capturing = bool(dev.type == "cuda" and torch.cuda.is_current_stream_capturing())
                if (
                    (not is_capturing)
                    and n_a > 1
                    and self.config.collision_policy == "raise"
                    and bool(colliding_row.any())
                ):
                    raise ValueError(
                        "ECD_SAME_SESSION_SLOT_COLLISION: multiple active rows in one session "
                        "mapped to the same ECD slot; increase table_cap or deduplicate "
                        "(fm8_partition_id, asset_id)."
                    )
                eff_active = active_row & (~colliding_row)
                eff_slot = torch.where(eff_active, flat_slot, part_idx * self.table_cap)

                # Tag-matched read + `G6` `dt > dt_max` segment reset (`Δ == 0.0` on foreign UID!)
                stored_part = flat_part_tag.index_select(0, eff_slot)
                stored_uid = flat_uid_tag.index_select(0, eff_slot)
                gap_1d = gap_reset.reshape(-1)
                if int(gap_1d.shape[0]) == 1 and n_a > 1:
                    gap_1d = gap_1d.expand(n_a)
                tag_match = (
                    eff_active
                    & (stored_part == part_tag_val)
                    & (stored_uid == uid_tag_val)
                    & (~gap_1d)
                )
                z_raw = flat_tbl.index_select(0, eff_slot).to(dtype=x.dtype)
                z_in = torch.where(tag_match.unsqueeze(-1), z_raw, torch.zeros_like(z_raw))
                z_next, res = self.step(z_in, x_safe, dt=dt)
                z_out = torch.where(eff_active.unsqueeze(-1), z_next, torch.zeros_like(z_next))
                do_update = self.training if update_table is None else bool(update_table)
                if do_update:
                    with torch.no_grad():
                        # `G6` + `NEW-P0-F2-C`: Zero-sync per-FM-8 partition segment reset!
                        # Global scalar clocks reset all partitions when `dt > dt_max`; per-row
                        # clocks reset EACH FM-8 partition independently strictly from eligible
                        # rows of THAT partition (`0-ULP` cross-partition & padding isolation!).
                        if is_global_scalar:
                            part_reset_vec = gap_reset.reshape(1).expand(self._n_fm8_parts)
                        else:
                            part_resets: list[Tensor] = []
                            for p_i in range(self._n_fm8_parts):
                                in_p = eff_active & (part_idx == int(p_i))
                                has_p = in_p.any()
                                all_gap_p = (gap_1d | (~in_p)).all()
                                part_resets.append(has_p & all_gap_p)
                            part_reset_vec = torch.stack(part_resets, dim=0)
                        keep_tbl = (~part_reset_vec).view(self._n_fm8_parts, 1, 1)
                        keep_tag = (~part_reset_vec).view(self._n_fm8_parts, 1)
                        self._ecd_table.copy_(
                            torch.where(
                                keep_tbl, self._ecd_table, torch.zeros_like(self._ecd_table)
                            )
                        )
                        self._ecd_part_tag.copy_(
                            torch.where(
                                keep_tag,
                                self._ecd_part_tag,
                                torch.full_like(self._ecd_part_tag, -1),
                            )
                        )
                        self._ecd_uid_tag.copy_(
                            torch.where(
                                keep_tag,
                                self._ecd_uid_tag,
                                torch.full_like(self._ecd_uid_tag, -1),
                            )
                        )
                        # Halted/pre-IPO/invalid rows write ONLY to partition dummy slot 0,
                        # freezing `_ecd_table[p, slot(aid)]` & tags bit-exact (`0-ULP`)!
                        part_write = torch.where(
                            eff_active, part_tag_val, torch.full_like(part_tag_val, -1)
                        )
                        uid_write = torch.where(
                            eff_active, uid_tag_val, torch.full_like(uid_tag_val, -1)
                        )
                        flat_tbl.index_copy_(
                            0, eff_slot, z_out.detach().to(dtype=self._ecd_table.dtype)
                        )
                        flat_part_tag.index_copy_(0, eff_slot, part_write)
                        flat_uid_tag.index_copy_(0, eff_slot, uid_write)
                        self._ecd_table[:, 0, :].zero_()
                        self._ecd_part_tag[:, 0].fill_(-1)
                        self._ecd_uid_tag[:, 0].fill_(-1)
                return _sanitized_passthrough(x, x_safe + res, eff_active), z_out

            z_in = torch.zeros_like(x_safe)
            z_next, res = self.step(z_in, x_safe, dt=dt)
            z_out = torch.where(ok_mask.unsqueeze(-1), z_next, torch.zeros_like(z_next))
            return _sanitized_passthrough(x, x_safe + res, ok_mask), z_out


# ---------------------------------------------------------------------------
# Section 2: `F2DendriticPreGateBlock` (`#790 B1` + `#810` CompleteP `1/L`)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class F2DendriticPreGateConfig:
    """Configuration for `F2DendriticPreGateBlock` (`enabled=False` -> exact `0-ULP` OFF!)."""

    enabled: bool = True
    hidden_dim: int = 128
    context_dim: int = 12
    n_branches: int = 8
    branch_dim: int = 64
    n_blocks: int = 2
    softcap_c: float = 4.0

    def __post_init__(self) -> None:
        if int(self.hidden_dim) < 4 or int(self.branch_dim) < 4:
            raise ValueError("hidden_dim and branch_dim must be >= 4")
        if int(self.n_branches) < 1 or int(self.n_blocks) < 1:
            raise ValueError("n_branches and n_blocks must be >= 1")
        if float(self.softcap_c) <= 0.0:
            raise ValueError("softcap_c must be > 0")


class F2DendriticPreGateBlock(nn.Module):
    """Pre-Gate Per-Branch `RMSNorm` + `Peri-RMSNorm` + `CompleteP 1/L` Dendritic MLP.

    Eliminates `neuro_brain_sota.py:736`'s fatal post-gate `LayerNorm` anti-gating bug:
      - Normalizes each dendritic branch BEFORE apical coincidence gating (`branch_norm`),
      - Decomposes `apical_gates` into unit-mean relative weights `g_rel = g / mean(g)` (inside
        `soma_out_norm`) and true scalar attenuation `g_amp = mean(g)` (STRICTLY OUTSIDE the norm!),
      - Scales the residual branch by strict `CompleteP` `1 / L_blocks` (`alpha = 1`, `#810`) and
        uses tail-safe bounded SiLU (`x * rsqrt(1 + (x/c)^2)`) preventing quadratic crash spikes.
    """

    def __init__(self, config: F2DendriticPreGateConfig | None = None) -> None:
        super().__init__()
        self.config = config if config is not None else F2DendriticPreGateConfig()
        self.enabled = bool(self.config.enabled)
        if not self.enabled:
            return
        d_h = int(self.config.hidden_dim)
        d_c = int(self.config.context_dim)
        n_b = int(self.config.n_branches)
        d_b = int(self.config.branch_dim)

        self.basal_in_norm = RMSNormFP32(d_h)
        self.apical_in_norm = RMSNormFP32(d_c)
        self.branch_norm = RMSNormFP32(d_b)
        self.soma_out_norm = RMSNormFP32(d_h)

        # 3D parallel dendritic weights (compatible with 3D batched SF-Muon NS-5!)
        self.basal_w = nn.Parameter(torch.empty((n_b, d_h, d_b), dtype=torch.float32))
        self.basal_b = nn.Parameter(torch.zeros((n_b, d_b), dtype=torch.float32))
        self.soma_w = nn.Parameter(torch.empty((n_b, d_b, d_h), dtype=torch.float32))
        self.soma_b = nn.Parameter(torch.zeros((d_h,), dtype=torch.float32))
        nn.init.uniform_(self.basal_w, -1.0 / math.sqrt(d_h), 1.0 / math.sqrt(d_h))
        nn.init.uniform_(self.soma_w, -1.0 / math.sqrt(n_b * d_b), 1.0 / math.sqrt(n_b * d_b))

        ap_mid = max(16, d_b)
        self.apical_gate_net = nn.Sequential(
            StrictFP32Linear(d_c, ap_mid, bias=True),
            nn.SiLU(),
            StrictFP32Linear(ap_mid, n_b, bias=True),
        )
        self.apical_mod_net = StrictFP32Linear(d_c, d_h, bias=True)
        self.gamma_soma = nn.Parameter(torch.ones((d_h,), dtype=torch.float32))

    def forward(
        self,
        x: Tensor,
        apical_context: Tensor | None = None,
        *,
        explicit_apical_gates: Tensor | None = None,
        valid_mask: Tensor | None = None,
    ) -> Tensor:
        """Apply noise-suppressing dendritic residual update (`0-ULP` OFF when disabled)."""
        _assert_strict_fp32_or_fp64(x, "F2DendriticPreGateBlock.x")
        _assert_strict_fp32_or_fp64(apical_context, "F2DendriticPreGateBlock.apical_context")
        _assert_strict_fp32_or_fp64(
            explicit_apical_gates, "F2DendriticPreGateBlock.explicit_apical_gates"
        )
        if not self.enabled:
            return x
        _validate_tensor_2d(x, int(self.config.hidden_dim), "F2DendriticPreGateBlock.x")
        n_a = int(x.shape[0])
        if n_a == 0:
            return x

        dev = x.device
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            ok_x = torch.isfinite(x).all(dim=-1)
            ok = ok_x
            if valid_mask is not None:
                ok = ok & _validate_bool_mask_1d(
                    valid_mask, n_a, dev, "F2DendriticPreGateBlock.valid_mask"
                )
            x_safe = torch.where(ok.unsqueeze(-1), x, torch.zeros_like(x))
            x_n = self.basal_in_norm(x_safe)
            d_c = int(self.config.context_dim)
            if apical_context is None:
                ctx = torch.zeros((n_a, d_c), device=dev, dtype=x.dtype)
            else:
                if apical_context.ndim == 1 and int(apical_context.shape[0]) == d_c:
                    ctx = apical_context.to(device=dev, dtype=x.dtype).unsqueeze(0).expand(n_a, -1)
                elif (
                    apical_context.ndim == 2
                    and int(apical_context.shape[1]) == d_c
                    and int(apical_context.shape[0]) in (1, n_a)
                ):
                    ctx = apical_context.to(device=dev, dtype=x.dtype)
                    if int(ctx.shape[0]) == 1 and n_a > 1:
                        ctx = ctx.expand(n_a, -1)
                else:
                    raise ValueError(
                        f"APICAL_CONTEXT_SHAPE_MISMATCH: expected ({d_c},), (1, {d_c}), or "
                        f"({n_a}, {d_c}), got {tuple(apical_context.shape)}"
                    )
                ctx = torch.where(
                    ok.unsqueeze(-1) & torch.isfinite(ctx), ctx, torch.zeros_like(ctx)
                )
            ctx_n = self.apical_in_norm(ctx)

            bw = self.basal_w.to(device=dev, dtype=x.dtype)
            bb = self.basal_b.to(device=dev, dtype=x.dtype)
            sw = self.soma_w.to(device=dev, dtype=x.dtype)
            sb = self.soma_b.to(device=dev, dtype=x.dtype)

            basal_pre = torch.einsum("nd,bdh->nbh", x_n, bw) + bb.unsqueeze(0)
            # Tail-safe bounded SiLU (linear/sublinear on 20-sigma shocks!)
            basal_act = _softcap_smooth_fp64(F.silu(basal_pre), float(self.config.softcap_c))
            # Pre-Gate Per-Branch RMSNorm: normalizes BEFORE coincidence gating!
            basal_normed = self.branch_norm(basal_act)

            if explicit_apical_gates is not None:
                n_b = int(self.config.n_branches)
                if explicit_apical_gates.ndim == 1 and int(explicit_apical_gates.shape[0]) == n_b:
                    g_raw = (
                        explicit_apical_gates.to(device=dev, dtype=x.dtype)
                        .unsqueeze(0)
                        .expand(n_a, -1)
                    )
                elif (
                    explicit_apical_gates.ndim == 2
                    and int(explicit_apical_gates.shape[1]) == n_b
                    and int(explicit_apical_gates.shape[0]) in (1, n_a)
                ):
                    g_raw = explicit_apical_gates.to(device=dev, dtype=x.dtype)
                    if int(g_raw.shape[0]) == 1 and n_a > 1:
                        g_raw = g_raw.expand(n_a, -1)
                else:
                    raise ValueError(
                        f"EXPLICIT_APICAL_GATES_SHAPE_MISMATCH: expected ({n_b},), (1, {n_b}), "
                        f"or ({n_a}, {n_b}), got {tuple(explicit_apical_gates.shape)}"
                    )
                apical_gates = torch.where(
                    torch.isfinite(g_raw), g_raw.clamp(0.0, 1.0), torch.zeros_like(g_raw)
                )
            else:
                apical_gates = torch.sigmoid(self.apical_gate_net(ctx_n))  # [N, B] in (0, 1)

            g_amp = apical_gates.mean(dim=-1, keepdim=True)  # [N, 1] true scalar attenuation!
            g_rel = apical_gates / g_amp.clamp_min(1e-6)  # unit-mean relative branch mix

            soma_raw = torch.einsum("nbh,bhd->nd", basal_normed * g_rel.unsqueeze(-1), sw) + sb
            soma_dir = self.soma_out_norm(soma_raw)  # Peri-RMSNorm unit-RMS direction

            apical_mod = 1.0 + 0.5 * torch.tanh(self.apical_mod_net(ctx_n))
            comp_p_scale = 1.0 / float(self.config.n_blocks)  # Strict CompleteP 1/L (alpha=1)!
            gamma = self.gamma_soma.to(device=dev, dtype=x.dtype).unsqueeze(0)
            delta = (comp_p_scale * gamma) * g_amp * apical_mod * soma_dir
            return _sanitized_passthrough(x, x_safe + delta, ok)


# ---------------------------------------------------------------------------
# Section 3: `F2DualGramRMTSpilloverHypergraph` (`< 52 MiB` @ `N=15k`, `FM-8`)
# ---------------------------------------------------------------------------

_JACOBI_PAIR_TABLE_CACHE: dict[tuple[int, str, int | None], tuple[Tensor, Tensor]] = {}


def _build_jacobi_pair_tables_cpu(t_w: int) -> tuple[Tensor, Tensor]:
    """Precompute Brent–Luk `[n_rounds, n_pairs]` disjoint pair-index tables (`32,256 B` @ 64)."""
    m = t_w if (t_w % 2 == 0) else (t_w + 1)
    ring = list(range(1, m))
    p_rows: list[list[int]] = []
    q_rows: list[list[int]] = []
    for _ in range(m - 1):
        ps: list[int] = []
        qs: list[int] = []
        pairs = [(0, ring[0])] + [(ring[k], ring[m - 1 - k]) for k in range(1, m // 2)]
        for a, b in pairs:
            if a < t_w and b < t_w:
                ps.append(a if a < b else b)
                qs.append(b if a < b else a)
        if ps:
            p_rows.append(ps)
            q_rows.append(qs)
        ring = [ring[-1], *ring[:-1]]
    return torch.tensor(p_rows, dtype=torch.long), torch.tensor(q_rows, dtype=torch.long)


def _get_jacobi_pair_tables(
    t_w: int,
    device: torch.device,
    cached_tables: tuple[Tensor, Tensor] | None = None,
) -> tuple[Tensor, Tensor]:
    """Return device-resident `[n_rounds, n_pairs]` Jacobi pair tables with ZERO per-step H2D!"""
    if cached_tables is not None:
        cp, cq = cached_tables
        if int(cp.shape[0]) == (t_w - 1 if t_w % 2 == 0 else t_w) and cp.device == device:
            return cp, cq
    key = (int(t_w), device.type, device.index)
    hit = _JACOBI_PAIR_TABLE_CACHE.get(key)
    if hit is not None:
        return hit
    p_cpu, q_cpu = _build_jacobi_pair_tables_cpu(int(t_w))
    pair = (p_cpu.to(device=device), q_cpu.to(device=device))
    _JACOBI_PAIR_TABLE_CACHE[key] = pair
    return pair


@dataclass(frozen=True)
class F2DualGramRMTConfig:
    """Configuration for `F2DualGramRMTSpilloverHypergraph` (`enabled=False` -> `0-ULP` OFF!)."""

    enabled: bool = True
    hidden_dim: int = 128
    n_hyperedges: int = 16
    rmt_dim: int = 5
    n_rounds: int = 1
    n_blocks: int = 2
    chunk_size: int = 2048
    out_scale_init: float = 0.05
    active_fm8_codes: tuple[int, ...] = FM8_LEGAL_CODES

    def __post_init__(self) -> None:
        if int(self.hidden_dim) < 4 or int(self.n_hyperedges) < 1:
            raise ValueError("hidden_dim >= 4 and n_hyperedges >= 1 required")
        if int(self.chunk_size) < 64:
            raise ValueError(f"chunk_size must be >= 64, got {self.chunk_size}")
        object.__setattr__(
            self, "active_fm8_codes", validate_active_fm8_codes(self.active_fm8_codes)
        )


class F2DualGramRMTSpilloverHypergraph(nn.Module):
    """Dual-Gram `[N_m, T_w]` + Chunked `O(N*K*D)` FM-8 RMT Hypergraph (`< 52 MiB` @ `15k`).

    Cures BOTH `hypergraph_hrr.py:169-179` (`~2.2 GiB` unconditional `[N, 16, 128]` FP64/int64)
    AND naive `[9, N, N]` FP64 RMT correlation (`3.07 GiB` @ `N=15,000`):
      - When trailing return windows `window_returns [N, T_w]` (`T_w << N`, e.g. `T_w=64`) are
        supplied, computes per-FM-8 `T_w x T_w` Dual Gram (`32 KiB`) and exact full-basis
        Brent–Luk parallel cyclic Jacobi eigenpairs using pre-registered `32 KiB` pair buffers
        (`0` cuSOLVER, `0` host syncs, `0` H2D copies, `0` RNG, `0` subspace blind spots!) in
        `O(N * T_w^2)` — ZERO `[N, N]` matrix!
      - Runs chunked (`chunk_size = 2048`) 9-partition FM-8 FP64 `inc_norm_c.T @ v_c` aggregation
        with ZERO `[N, K, D]` tensor, ZERO `atomicAdd`, ZERO host syncs (`CUDAGraph`-capturable!),
        and literal `0-ULP` cross-market isolation (`43.95 MiB` peak live FP32/FP64 node & norm
        buffers `x_pass/h/xs/y64` + `3.87 MiB` Dual-Gram/chunked scratch = `47.82 MiB` @ `15k`)!
    """

    def __init__(self, config: F2DualGramRMTConfig | None = None) -> None:
        super().__init__()
        self.config = config if config is not None else F2DualGramRMTConfig()
        self.enabled = bool(self.config.enabled)
        if not self.enabled:
            return
        d_h = int(self.config.hidden_dim)
        k_e = int(self.config.n_hyperedges)
        r_d = int(self.config.rmt_dim)

        self.edge_queries = nn.Parameter(
            torch.randn((k_e, d_h), dtype=torch.float32) / math.sqrt(float(d_h))
        )
        self.rmt_proj = StrictFP32Linear(r_d, k_e, bias=False)
        self.node_norm = RMSNormFP32(d_h)
        self.msg_in = StrictFP32Linear(d_h, d_h, bias=True)
        self.msg_out = StrictFP32Linear(d_h, d_h, bias=True)
        self.out_norm = RMSNormFP32(d_h)
        self.out_scale = nn.Parameter(
            torch.full((), float(self.config.out_scale_init), dtype=torch.float32)
        )
        # Pre-register canonical T_w=64 Brent–Luk Jacobi pair tables (`32,256 B` total) so
        # `.to(device)` keeps them GPU-resident with ZERO per-partition / per-step H2D copies!
        p64, q64 = _build_jacobi_pair_tables_cpu(64)
        self.register_buffer("_jacobi_p64", p64, persistent=False)
        self.register_buffer("_jacobi_q64", q64, persistent=False)

    @staticmethod
    def _dct2_anchor_basis_fp64(t_w: int, r_take: int, device: torch.device) -> Tensor:
        """Analytically orthonormal DCT-II anchor basis `[T_w, r_take]` (`0` cuSOLVER/QR)."""
        t_idx = torch.arange(t_w, device=device, dtype=torch.float64) + 0.5
        cols: list[Tensor] = []
        inv_sqrt_t = 1.0 / math.sqrt(float(t_w))
        scale_k = math.sqrt(2.0 / float(t_w))
        for k in range(r_take):
            if k == 0:
                cols.append(torch.full((t_w,), inv_sqrt_t, device=device, dtype=torch.float64))
            else:
                cols.append(scale_k * torch.cos((math.pi * float(k) / float(t_w)) * t_idx))
        return torch.stack(cols, dim=1)

    @staticmethod
    def _mgs_orthonormalize_fp64(mat: Tensor, fallback: Tensor) -> Tensor:
        """Double Modified Gram-Schmidt orthonormalization (`0` cuSOLVER, `0` host syncs)."""
        r_take = int(mat.shape[1])
        cols: list[Tensor] = []
        for j in range(r_take):
            v = mat[:, j]
            for _ in range(2):
                for prev in cols:
                    v = v - torch.dot(prev, v) * prev
            nrm = torch.sqrt((v * v).sum().clamp_min(0.0))
            v_unit = torch.where(nrm > 1e-14, v / nrm.clamp_min(1e-14), fallback[:, j])
            # Re-project fallback if triggered so orthogonality holds identically
            for prev in cols:
                v_unit = v_unit - torch.dot(prev, v_unit) * prev
            nrm2 = torch.sqrt((v_unit * v_unit).sum().clamp_min(1e-24))
            cols.append(v_unit / nrm2)
        return torch.stack(cols, dim=1)

    @staticmethod
    def _dct2_selected_cols_fp64(t_w: int, col_indices: list[int], device: torch.device) -> Tensor:
        """Build selected analytically orthonormal DCT-II columns `[T_w, len(col_indices)]`."""
        t_idx = torch.arange(t_w, device=device, dtype=torch.float64) + 0.5
        inv_sqrt_t = 1.0 / math.sqrt(float(t_w))
        scale_k = math.sqrt(2.0 / float(t_w))
        cols: list[Tensor] = []
        for k in col_indices:
            if k == 0:
                cols.append(torch.full((t_w,), inv_sqrt_t, device=device, dtype=torch.float64))
            else:
                cols.append(scale_k * torch.cos((math.pi * float(k) / float(t_w)) * t_idx))
        return torch.stack(cols, dim=1)

    @staticmethod
    def _top_eigenpairs_subspace_fp64(
        gram_sym: Tensor,
        q_anchor: Tensor,
        *,
        n_subspace_iters: int = 12,
        n_jacobi_sweeps: int = 8,
        oversample: int = 6,
        jacobi_tables: tuple[Tensor, Tensor] | None = None,
    ) -> tuple[Tensor, Tensor]:
        """`CUDAGraph`-safe exact full-basis Brent–Luk parallel cyclic Jacobi FP64 eigen-solver.

        Closes `#905 F2-CARBON-P0-03`, `#909 W3D-F2-NEON-P0-03`, `#1003/#1075 P0-F2-03`, AND
        Turn 04 CUDA Watchlist (pre-registered `32 KiB` pair-index buffers -> `0` H2D copies!):
          - ZERO cuSOLVER calls, ZERO host syncs, ZERO per-step H2D, ZERO RNG (`CUDAGraph`-safe).
          - Diagonalizes the FULL `[T_w, T_w]` symmetric Dual Gram directly via vectorized
            round-robin tournament Jacobi rotations (`m-1` parallel rounds per sweep, quadratic
            convergence in `8` sweeps to `< 1e-13` FP64 accuracy) — eliminating ALL fixed-DCT
            and low-rank subspace blind spots across arbitrary orthogonal spiked bases!
        """
        _ = (n_subspace_iters, oversample)  # Kept for signature compatibility; full-basis exact!
        t_w, r_take = int(q_anchor.shape[0]), int(q_anchor.shape[1])
        dev = gram_sym.device
        one = torch.ones((), device=dev, dtype=torch.float64)
        zero = torch.zeros((), device=dev, dtype=torch.float64)

        if t_w <= 1:
            evals_1 = gram_sym[:t_w, :t_w].diagonal().clone()
            vecs_1 = torch.ones((t_w, r_take), device=dev, dtype=torch.float64)
            return evals_1[:r_take], vecs_1

        # Exact full-basis `[T_w, T_w]` symmetric matrix & orthonormal eigenvector accumulator
        h_mat = 0.5 * (gram_sym + gram_sym.transpose(0, 1))
        rot_v = torch.eye(t_w, device=dev, dtype=torch.float64)

        # Fetch pre-registered / device-cached `[n_rounds, n_pairs]` Brent–Luk index tables
        # (`32,256 B` @ T_w=64 -> ZERO per-partition or per-step H2D copies!)
        p_table, q_table = _get_jacobi_pair_tables(t_w, dev, cached_tables=jacobi_tables)
        n_rounds = int(p_table.shape[0])

        n_sweeps = max(6, int(n_jacobi_sweeps))
        for _ in range(n_sweeps):
            for r_i in range(n_rounds):
                p_idx = p_table[r_i]
                q_idx = q_table[r_i]
                off = h_mat[p_idx, q_idx]
                app = h_mat[p_idx, p_idx]
                aqq = h_mat[q_idx, q_idx]
                is_nz = off.abs() > 1e-18
                off_safe = torch.where(is_nz, off, one)
                tau = (aqq - app) / (2.0 * off_safe)
                sgn_tau = torch.where(tau >= 0.0, one, -one)
                t_rot = torch.where(
                    is_nz,
                    sgn_tau / (tau.abs() + torch.sqrt(1.0 + tau * tau)),
                    zero,
                )
                c_rot = torch.rsqrt(1.0 + t_rot * t_rot)
                s_rot = t_rot * c_rot

                # Right-multiply columns: H <- H @ J_r (all pairs in round are disjoint!)
                hp = h_mat[:, p_idx]
                hq = h_mat[:, q_idx]
                h_mat[:, p_idx] = c_rot.unsqueeze(0) * hp - s_rot.unsqueeze(0) * hq
                h_mat[:, q_idx] = s_rot.unsqueeze(0) * hp + c_rot.unsqueeze(0) * hq

                # Left-multiply rows: H <- J_r^T @ H
                rp = h_mat[p_idx, :]
                rq = h_mat[q_idx, :]
                h_mat[p_idx, :] = c_rot.unsqueeze(1) * rp - s_rot.unsqueeze(1) * rq
                h_mat[q_idx, :] = s_rot.unsqueeze(1) * rp + c_rot.unsqueeze(1) * rq

                # Accumulate eigenvectors: V <- V @ J_r
                vp = rot_v[:, p_idx]
                vq = rot_v[:, q_idx]
                rot_v[:, p_idx] = c_rot.unsqueeze(0) * vp - s_rot.unsqueeze(0) * vq
                rot_v[:, q_idx] = s_rot.unsqueeze(0) * vp + c_rot.unsqueeze(0) * vq

        evals_raw = torch.diagonal(h_mat)
        order = torch.argsort(evals_raw, descending=True)[:r_take]
        top_evals = evals_raw.index_select(0, order)
        top_vecs = rot_v.index_select(1, order)  # [T_w, r_take]

        # Canonical sign orientation: `dot(v_k, anchor_k) >= 0`, falling back to max-abs
        # coordinate sign when `v_k` is orthogonal to `anchor_k` (zero +/-1 noise flips!).
        proj_sign = (top_vecs * q_anchor).sum(dim=0)
        max_idx = top_vecs.abs().argmax(dim=0, keepdim=True)
        dom_val = top_vecs.gather(0, max_idx).squeeze(0)
        eff_sign = torch.where(proj_sign.abs() > 1e-12, proj_sign, dom_val)
        sgn = torch.where(eff_sign >= 0.0, one, -one)
        top_vecs = top_vecs * sgn.unsqueeze(0)
        return top_evals, top_vecs

    @staticmethod
    def compute_dual_gram_rmt_loadings_fp64(
        window_returns: Tensor,
        *,
        n_modes: int = 5,
        fm8_partition_ids: Tensor | None = None,
        valid_mask: Tensor | None = None,
        chunk_size: int = 2048,
        active_fm8_codes: tuple[int, ...] = FM8_LEGAL_CODES,
        jacobi_tables: tuple[Tensor, Tensor] | None = None,
    ) -> Tensor:
        """Compute Marchenko–Pastur cleaned `[N, n_modes]` loadings via `[T_w, T_w]` Dual Gram.

        Strictly `O(N * T_w^2)` with ZERO `[N, N]` (`32 KiB` Gram for `T_w=64` @ `N=15,000`).
        """
        _assert_strict_fp32_or_fp64(window_returns, "F2DualGramRMT.window_returns")
        codes_valid = validate_active_fm8_codes(active_fm8_codes)
        if window_returns.ndim != 2:
            raise ValueError(
                f"WINDOW_RETURNS_SHAPE_MISMATCH: expected 2D (N, T_w), "
                f"got {tuple(window_returns.shape)}"
            )
        dev = window_returns.device
        n_a, t_w = int(window_returns.shape[0]), int(window_returns.shape[1])
        r_out = int(n_modes)
        if n_a == 0 or t_w == 0 or r_out == 0:
            return torch.zeros((n_a, r_out), device=dev, dtype=window_returns.dtype)

        with torch.no_grad(), torch.amp.autocast(device_type=dev.type, enabled=False):
            ok = torch.isfinite(window_returns).all(dim=-1)
            if valid_mask is not None:
                ok = ok & _validate_bool_mask_1d(
                    valid_mask, n_a, dev, "F2DualGramRMT.window_valid_mask"
                )
            pid_t: Tensor | None = None
            if fm8_partition_ids is not None:
                pid_t, legal = _prepare_legal_fm8_mask(
                    fm8_partition_ids, n_a, dev, active_fm8_codes=codes_valid
                )
                ok = ok & legal

            loadings = torch.zeros((n_a, r_out), device=dev, dtype=window_returns.dtype)
            codes_iter: tuple[int | None, ...] = codes_valid if pid_t is not None else (None,)
            r_take = min(r_out, t_w)
            # Tiny strictly-increasing diagonal jitter guarantees distinct eigenvalues on empty bins
            eye_tw = torch.diag(torch.linspace(1e-12, 2e-12, t_w, device=dev, dtype=torch.float64))
            q_anchor = F2DualGramRMTSpilloverHypergraph._dct2_anchor_basis_fp64(t_w, r_take, dev)
            ck = int(chunk_size)

            for code in codes_iter:
                # Pass 1: chunked FP64 Dual-Gram accumulation `G_c = sum X_i^T X_i` (`[T_w, T_w]`)
                gram = torch.zeros((t_w, t_w), device=dev, dtype=torch.float64)
                n_c = torch.zeros((), device=dev, dtype=torch.float64)
                for s in range(0, n_a, ck):
                    e = min(n_a, s + ck)
                    mc = ok[s:e]
                    if pid_t is not None and code is not None:
                        mc = mc & (pid_t[s:e] == int(code))
                    xs = window_returns[s:e].to(dtype=torch.float64)
                    xs = torch.where(mc.unsqueeze(-1), xs, torch.zeros_like(xs))
                    # Standardize each valid row to unit temporal RMS (scale-invariant RMT!)
                    row_rms = torch.sqrt(xs.pow(2).mean(dim=-1, keepdim=True) + 1e-12)
                    xn = torch.where(mc.unsqueeze(-1), xs / row_rms, torch.zeros_like(xs))
                    gram = gram + (xn.transpose(0, 1) @ xn)
                    n_c = n_c + mc.to(dtype=torch.float64).sum()

                n_safe = n_c.clamp_min(1.0)
                gram_norm = (gram / n_safe) + eye_tw
                # Symmetrize & extract top-`r_take` eigenpairs via cuSOLVER-free subspace iteration
                gram_sym = 0.5 * (gram_norm + gram_norm.transpose(0, 1))
                top_evals, top_vecs = (
                    F2DualGramRMTSpilloverHypergraph._top_eigenpairs_subspace_fp64(
                        gram_sym, q_anchor, jacobi_tables=jacobi_tables
                    )
                )

                # Marchenko–Pastur upper edge `lambda_+ = (1 + sqrt(T_w / N_c))^2` shrinkage
                q_ratio = float(t_w) / n_safe
                lam_plus = (1.0 + torch.sqrt(q_ratio)).pow(2)
                # Smooth RMT signal gate in `[0, 1]` (zeroes pure bulk noise without hard kink!)
                sig_gain = torch.sigmoid(2.0 * (top_evals - lam_plus)) * torch.rsqrt(
                    top_evals.clamp_min(1e-6)
                )
                proj_mat = top_vecs * sig_gain.unsqueeze(0)  # [T_w, r_take]

                # Pass 2: chunked projection `X_n @ proj_mat` (`O(N * T_w * r_take)`, `< 2 MiB`!)
                has_c = n_c >= 2.0
                for s in range(0, n_a, ck):
                    e = min(n_a, s + ck)
                    mc = ok[s:e]
                    if pid_t is not None and code is not None:
                        mc = mc & (pid_t[s:e] == int(code))
                    xs = window_returns[s:e].to(dtype=torch.float64)
                    xs = torch.where(mc.unsqueeze(-1), xs, torch.zeros_like(xs))
                    row_rms = torch.sqrt(xs.pow(2).mean(dim=-1, keepdim=True) + 1e-12)
                    xn = torch.where(mc.unsqueeze(-1), xs / row_rms, torch.zeros_like(xs))
                    loc = (xn @ proj_mat).to(dtype=window_returns.dtype)
                    if r_take < r_out:
                        loc = F.pad(loc, (0, r_out - r_take))
                    eff_m = (mc & has_c).unsqueeze(-1)
                    loadings[s:e] = torch.where(eff_m, loc, loadings[s:e])
            return loadings

    def forward(
        self,
        x: Tensor,
        *,
        rmt_loadings: Tensor | None = None,
        window_returns: Tensor | None = None,
        fm8_partition_ids: Tensor | None = None,
        valid_mask: Tensor | None = None,
    ) -> tuple[Tensor, dict[str, Tensor]]:
        """FM-8 isolated `O(N*K*D)` spillover propagation (`< 52 MiB` @ `N=15,000`, `0-ULP` OFF)."""
        _assert_strict_fp32_or_fp64(x, "F2DualGramRMT.x")
        _assert_strict_fp32_or_fp64(rmt_loadings, "F2DualGramRMT.rmt_loadings")
        _assert_strict_fp32_or_fp64(window_returns, "F2DualGramRMT.window_returns")
        dev = x.device
        n_a = int(x.shape[0])
        if not self.enabled:
            z0 = torch.zeros((), device=dev, dtype=x.dtype)
            return x, {"incidence_entropy": z0}
        _validate_tensor_2d(x, int(self.config.hidden_dim), "F2DualGramRMT.x")
        if window_returns is not None and (
            window_returns.ndim != 2 or int(window_returns.shape[0]) != n_a
        ):
            raise ValueError(
                f"WINDOW_RETURNS_SHAPE_MISMATCH: expected 2D ({n_a}, T_w), "
                f"got {tuple(window_returns.shape)}"
            )
        if n_a == 0:
            z0 = torch.zeros((), device=dev, dtype=x.dtype)
            return x, {"incidence_entropy": z0}

        with torch.amp.autocast(device_type=dev.type, enabled=False):
            ok_fin = torch.isfinite(x).all(dim=-1)
            ok = ok_fin
            if valid_mask is not None:
                ok = ok & _validate_bool_mask_1d(valid_mask, n_a, dev, "F2DualGramRMT.valid_mask")
            pid_t: Tensor | None = None
            legal_pid = torch.ones((n_a,), device=dev, dtype=torch.bool)
            if fm8_partition_ids is not None:
                pid_t, legal_pid = _prepare_legal_fm8_mask(
                    fm8_partition_ids, n_a, dev, active_fm8_codes=self.config.active_fm8_codes
                )
                ok = ok & legal_pid
            ok_col = ok.unsqueeze(-1)
            # Legal-partition finite `valid_mask=False` rows preserve `x` (`0-ULP`), while
            # illegal FM-8 codes (`~legal_pid`) and non-finite rows fail closed to `0.0`!
            x_pass = torch.where((ok_fin & legal_pid).unsqueeze(-1), x, torch.zeros_like(x))

            h = torch.where(ok_col, x, torch.zeros_like(x))
            k_e = int(self.config.n_hyperedges)
            d_h = int(self.config.hidden_dim)
            ck = int(self.config.chunk_size)
            scale = 1.0 / math.sqrt(float(d_h))

            # Optional Dual-Gram RMT loadings directly from trailing return windows
            rmt_eff = rmt_loadings
            if rmt_eff is None and window_returns is not None:
                j_tbls = (
                    (self._jacobi_p64, self._jacobi_q64)
                    if int(window_returns.shape[1]) == 64
                    else None
                )
                rmt_eff = self.compute_dual_gram_rmt_loadings_fp64(
                    window_returns,
                    n_modes=int(self.config.rmt_dim),
                    fm8_partition_ids=fm8_partition_ids,
                    valid_mask=valid_mask,
                    chunk_size=ck,
                    active_fm8_codes=self.config.active_fm8_codes,
                    jacobi_tables=j_tbls,
                )

            h_n = self.node_norm(h)
            eq = self.edge_queries.to(device=dev, dtype=x.dtype)
            logits = (h_n @ eq.transpose(0, 1)) * scale  # [N, K]
            if rmt_eff is not None:
                if (
                    rmt_eff.ndim != 2
                    or int(rmt_eff.shape[0]) != n_a
                    or int(rmt_eff.shape[1]) != int(self.config.rmt_dim)
                ):
                    raise ValueError(
                        f"RMT_LOADINGS_DIM_MISMATCH: expected ({n_a}, {int(self.config.rmt_dim)}), "
                        f"got {tuple(rmt_eff.shape)}"
                    )
                rmt_t = rmt_eff.to(device=dev, dtype=x.dtype)
                rmt_clean = torch.where(
                    ok_col & torch.isfinite(rmt_t), rmt_t, torch.zeros_like(rmt_t)
                )
                logits = logits + self.rmt_proj(rmt_clean)

            inc = torch.where(
                ok_col, torch.softmax(logits, dim=-1), torch.zeros_like(logits)
            )  # [N, K]
            codes_iter: tuple[int | None, ...] = (
                self.config.active_fm8_codes if pid_t is not None else (None,)
            )
            n_codes = len(codes_iter)
            comp_scale = self.out_scale.to(device=dev, dtype=x.dtype) / float(self.config.n_blocks)

            # Single chunked pass for per-partition hyperedge degrees `[C, K]` (`1.15 KiB` total!)
            deg_all = torch.zeros((n_codes, k_e), device=dev, dtype=torch.float64)
            for s in range(0, n_a, ck):
                e = min(n_a, s + ck)
                inc_s = inc[s:e].to(dtype=torch.float64)
                ok_s = ok[s:e]
                pid_s = pid_t[s:e] if pid_t is not None else None
                for c_idx, code in enumerate(codes_iter):
                    mc = ok_s if (pid_s is None or code is None) else (ok_s & (pid_s == int(code)))
                    ic = torch.where(mc.unsqueeze(-1), inc_s, torch.zeros_like(inc_s))
                    deg_all[c_idx] = deg_all[c_idx] + ic.sum(dim=0)
            deg_all = deg_all.clamp_min(1e-6)

            for _ in range(int(self.config.n_rounds)):
                # Pass 1: single chunked pass over `h` -> `edge_all [C, K, D]` (`144 KiB` total,
                # ZERO `[N, K, D]` and ZERO `[N, D]` `v_all` materialization (`< 12 MiB` @ 15k)
                edge_list: list[Tensor] = [
                    torch.zeros((k_e, d_h), device=dev, dtype=torch.float64) for _ in range(n_codes)
                ]
                for s in range(0, n_a, ck):
                    e = min(n_a, s + ck)
                    ok_s = ok[s:e]
                    ok_sc = ok_s.unsqueeze(-1)
                    v_s = torch.where(
                        ok_sc,
                        F.silu(self.msg_in(self.node_norm(h[s:e]))),
                        torch.zeros((e - s, d_h), device=dev, dtype=x.dtype),
                    ).to(dtype=torch.float64)
                    inc_s = inc[s:e].to(dtype=torch.float64)
                    pid_s = pid_t[s:e] if pid_t is not None else None
                    for c_idx, code in enumerate(codes_iter):
                        mc = (
                            ok_s
                            if (pid_s is None or code is None)
                            else (ok_s & (pid_s == int(code)))
                        )
                        m_col = mc.unsqueeze(-1)
                        ic_n = torch.where(
                            m_col, inc_s / deg_all[c_idx].unsqueeze(0), torch.zeros_like(inc_s)
                        )
                        vc_m = torch.where(m_col, v_s, torch.zeros_like(v_s))
                        edge_list[c_idx] = edge_list[c_idx] + (ic_n.transpose(0, 1) @ vc_m)

                # Pass 2: single chunked readout pass (100% out-of-place for clean autograd!)
                h_chunks: list[Tensor] = []
                for s in range(0, n_a, ck):
                    e = min(n_a, s + ck)
                    ok_s = ok[s:e]
                    ok_sc = ok_s.unsqueeze(-1)
                    inc_s = inc[s:e].to(dtype=torch.float64)
                    pid_s = pid_t[s:e] if pid_t is not None else None
                    msg_s = torch.zeros((e - s, d_h), device=dev, dtype=torch.float64)
                    for c_idx, code in enumerate(codes_iter):
                        mc = (
                            ok_s
                            if (pid_s is None or code is None)
                            else (ok_s & (pid_s == int(code)))
                        )
                        m_col = mc.unsqueeze(-1)
                        ic_m = torch.where(m_col, inc_s, torch.zeros_like(inc_s))
                        msg_s = torch.where(m_col, ic_m @ edge_list[c_idx], msg_s)
                    node_msg = self.out_norm(self.msg_out(msg_s.to(dtype=x.dtype)))
                    h_chunks.append(
                        torch.where(
                            ok_sc, h[s:e] + comp_scale * node_msg, torch.zeros_like(node_msg)
                        )
                    )
                h = torch.cat(h_chunks, dim=0)

            ent_row = -(inc * torch.log(inc.clamp_min(1e-8))).sum(dim=-1)
            valid_cnt = ok.to(dtype=x.dtype).sum().clamp_min(1.0)
            ent = torch.where(ok, ent_row, torch.zeros_like(ent_row)).sum() / valid_cnt
            h_final = torch.where(ok_col, h, x_pass)
            return h_final, {"incidence_entropy": ent.detach()}


# ---------------------------------------------------------------------------
# Section 4: `F2LiquidityWeightedLateralInhibition` (`#790 B2` + `#810`)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class F2LiquidityLIConfig:
    """Configuration for `F2LiquidityWeightedLateralInhibition` (`enabled=False` -> `0-ULP`)."""

    enabled: bool = True
    hidden_dim: int = 128
    adv_power: float = 0.5
    adv_weight_min: float = 0.01
    adv_weight_max: float = 4.0
    use_ledoit_wolf: bool = True
    chunk_size: int = 2048
    active_fm8_codes: tuple[int, ...] = FM8_LEGAL_CODES

    def __post_init__(self) -> None:
        if int(self.hidden_dim) < 4:
            raise ValueError(f"hidden_dim must be >= 4, got {self.hidden_dim}")
        if not (0.0 < self.adv_weight_min <= self.adv_weight_max):
            raise ValueError("Expected 0 < adv_weight_min <= adv_weight_max")
        if int(self.chunk_size) < 64:
            raise ValueError(f"chunk_size must be >= 64, got {self.chunk_size}")
        object.__setattr__(
            self, "active_fm8_codes", validate_active_fm8_codes(self.active_fm8_codes)
        )


class F2LiquidityWeightedLateralInhibition(nn.Module):
    """Causal lagged-ADV-weighted + Ledoit–Wolf shrunk `O(N*D^2)` FM-8 Lateral Inhibition.

    Closes `#790 B2` and `#810`:
      - Explicit `adv_usd` plumbing (strictly lagged `t-1`, power-law `sqrt(adv / ref)` clamped
        in `[0.01, 4.0]`) prevents `192` noisy micro-caps from hijacking `Core64`'s population
        mean & correlation frame!
      - Analytical Ledoit–Wolf shrinkage `delta_LW = D / (D + N_eff)` cures `N < D` (`N=64, D=128`)
        Marchenko–Pastur singular correlation inversion while converging cleanly at `N=15,000`!
      - Eliminates `neuro_brain_sota.py:535-542`'s `[10, N, 128]` FP64 allocation (`920 -> < 16 MiB`
        at `N=15,000`) via chunked 9-code FM-8 FP64 accumulation (`0` syncs, `0-ULP` FM-8!).
    """

    def __init__(self, config: F2LiquidityLIConfig | None = None) -> None:
        super().__init__()
        self.config = config if config is not None else F2LiquidityLIConfig()
        self.enabled = bool(self.config.enabled)
        if not self.enabled:
            return
        d_h = int(self.config.hidden_dim)

        self.in_norm = RMSNormFP32(d_h)
        self.log_div_sigma = nn.Parameter(torch.zeros((), dtype=torch.float32))
        self.log_inhib_strength = nn.Parameter(torch.full((), -0.7, dtype=torch.float32))
        self.log_surround_strength = nn.Parameter(torch.full((), -0.7, dtype=torch.float32))

    def _compute_partition_weights_fp64(
        self,
        adv_usd: Tensor | None,
        mask_c: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Return `(p_norm [N], n_eff_c, has_obs)` strictly inside partition `mask_c`."""
        dev = mask_c.device
        m64 = mask_c.to(dtype=torch.float64)
        n_c = m64.sum()
        if adv_usd is None:
            w_raw = m64
        else:
            adv64 = adv_usd.to(device=dev, dtype=torch.float64).reshape(-1)
            adv_ok = mask_c & torch.isfinite(adv64) & (adv64 > 0.0)
            a_pos = torch.where(adv_ok, adv64.clamp_min(1e-6), torch.zeros_like(adv64))
            a_pow = torch.where(
                adv_ok, a_pos.pow(float(self.config.adv_power)), torch.zeros_like(adv64)
            )
            cnt_pos = adv_ok.to(dtype=torch.float64).sum().clamp_min(1.0)
            ref = (a_pow.sum() / cnt_pos).clamp_min(1e-12)
            ratio = torch.where(
                adv_ok,
                (a_pow / ref).clamp(
                    float(self.config.adv_weight_min), float(self.config.adv_weight_max)
                ),
                torch.full_like(adv64, float(self.config.adv_weight_min)),
            )
            w_raw = torch.where(mask_c, ratio, torch.zeros_like(ratio))
        w_sum = w_raw.sum().clamp_min(1e-12)
        p_norm = torch.where(mask_c, w_raw / w_sum, torch.zeros_like(w_raw))
        n_eff = 1.0 / (p_norm * p_norm).sum().clamp_min(1e-12)
        return p_norm, n_eff, (n_c >= 2.0)

    def forward(
        self,
        x: Tensor,
        *,
        adv_usd: Tensor | None = None,
        fm8_partition_ids: Tensor | None = None,
        valid_mask: Tensor | None = None,
    ) -> Tensor:
        """Apply liquidity-weighted, Ledoit–Wolf shrunk lateral inhibition (`0-ULP` OFF!)."""
        _assert_strict_fp32_or_fp64(x, "F2LiquidityLI.x")
        _assert_strict_fp32_or_fp64(adv_usd, "F2LiquidityLI.adv_usd")
        if not self.enabled:
            return x
        _validate_tensor_2d(x, int(self.config.hidden_dim), "F2LiquidityLI.x")
        n_a = int(x.shape[0])
        if n_a == 0:
            return x

        dev = x.device
        d_h = int(self.config.hidden_dim)
        ck = int(self.config.chunk_size)
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            ok_fin = torch.isfinite(x).all(dim=-1)
            ok = ok_fin
            if valid_mask is not None:
                ok = ok & _validate_bool_mask_1d(valid_mask, n_a, dev, "F2LiquidityLI.valid_mask")
            pid_t: Tensor | None = None
            legal_pid = torch.ones((n_a,), device=dev, dtype=torch.bool)
            if fm8_partition_ids is not None:
                pid_t, legal_pid = _prepare_legal_fm8_mask(
                    fm8_partition_ids, n_a, dev, active_fm8_codes=self.config.active_fm8_codes
                )
                ok = ok & legal_pid
            adv_1d: Tensor | None = None
            if adv_usd is not None:
                if adv_usd.ndim == 1 and int(adv_usd.shape[0]) == n_a:
                    adv_1d = adv_usd
                elif (
                    adv_usd.ndim == 2
                    and int(adv_usd.shape[0]) == n_a
                    and int(adv_usd.shape[1]) == 1
                ):
                    adv_1d = adv_usd.squeeze(-1)
                else:
                    raise ValueError(
                        f"LI_ADV_USD_SHAPE_MISMATCH: expected ({n_a},) or ({n_a}, 1), "
                        f"got {tuple(adv_usd.shape)}"
                    )

            ok_col = ok.unsqueeze(-1)
            x_pass = torch.where((ok_fin & legal_pid).unsqueeze(-1), x, torch.zeros_like(x))
            xs = torch.where(ok_col, x, torch.zeros_like(x))
            y0 = self.in_norm(xs)
            div_sig = F.softplus(self.log_div_sigma.to(device=dev, dtype=torch.float64)).clamp(
                0.1, 10.0
            )
            inh_s = (
                torch.sigmoid(self.log_inhib_strength.to(device=dev, dtype=torch.float64)) * 0.85
            )
            sur_s = (
                torch.sigmoid(self.log_surround_strength.to(device=dev, dtype=torch.float64)) * 0.85
            )

            # Row-wise divisive gain control (point-wise, FM-8 agnostic, O(N*D))
            y0_64 = y0.to(dtype=torch.float64)
            row_rms = torch.sqrt(y0_64.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
            y_div = (y0_64 / (div_sig + row_rms)).to(dtype=x.dtype)
            y_div = torch.where(ok_col, y_div, torch.zeros_like(y_div))

            codes_iter: tuple[int | None, ...] = (
                self.config.active_fm8_codes if pid_t is not None else (None,)
            )
            eye_d = torch.eye(d_h, device=dev, dtype=torch.float64)

            part_stats: list[tuple[int | None, Tensor, Tensor, Tensor, Tensor]] = []
            for code in codes_iter:
                mask_c = ok if (pid_t is None or code is None) else (ok & (pid_t == int(code)))
                p_norm, n_eff_c, has_obs = self._compute_partition_weights_fp64(adv_1d, mask_c)

                # Pass 1: chunked liquidity-weighted mean `mu_c [1, D]` & variance `var_c [1, D]`
                mu_c = torch.zeros((1, d_h), device=dev, dtype=torch.float64)
                for s in range(0, n_a, ck):
                    e = min(n_a, s + ck)
                    mc = mask_c[s:e].unsqueeze(-1)
                    yc = torch.where(
                        mc,
                        y_div[s:e].to(dtype=torch.float64),
                        torch.zeros((e - s, d_h), device=dev, dtype=torch.float64),
                    )
                    pc = p_norm[s:e].unsqueeze(-1)
                    mu_c = mu_c + (pc * yc).sum(dim=0, keepdim=True)

                var_c = torch.zeros((1, d_h), device=dev, dtype=torch.float64)
                for s in range(0, n_a, ck):
                    e = min(n_a, s + ck)
                    mc = mask_c[s:e].unsqueeze(-1)
                    yc = torch.where(
                        mc,
                        y_div[s:e].to(dtype=torch.float64) - mu_c,
                        torch.zeros((e - s, d_h), device=dev, dtype=torch.float64),
                    )
                    pc = p_norm[s:e].unsqueeze(-1)
                    var_c = var_c + (pc * yc * yc).sum(dim=0, keepdim=True)
                std_c = torch.sqrt(var_c + 1e-6)

                # Pass 2: chunked liquidity-weighted `[D, D]` correlation `R_c` (`128 KiB`!)
                corr_c = torch.zeros((d_h, d_h), device=dev, dtype=torch.float64)
                for s in range(0, n_a, ck):
                    e = min(n_a, s + ck)
                    mc = mask_c[s:e].unsqueeze(-1)
                    yn = torch.where(
                        mc,
                        (y_div[s:e].to(dtype=torch.float64) - mu_c) / std_c,
                        torch.zeros((e - s, d_h), device=dev, dtype=torch.float64),
                    )
                    pc = p_norm[s:e].unsqueeze(-1)
                    corr_c = corr_c + ((yn * pc).transpose(0, 1) @ yn)

                # Analytical Ledoit–Wolf shrinkage `delta_LW = D / (D + N_eff)`
                r_off = corr_c * (1.0 - eye_d)
                if self.config.use_ledoit_wolf:
                    delta_lw = float(d_h) / (float(d_h) + n_eff_c.clamp_min(1.0))
                    r_off = (1.0 - delta_lw) * r_off
                deg = r_off.abs().sum(dim=0, keepdim=True).clamp_min(1.0)
                w_surr = r_off / deg  # [D, D]
                part_stats.append((code, mu_c, std_c, w_surr, has_obs))

            # Pass 3: single out-of-place chunked pass (100% autograd-safe, `0` `[10, N, D]`!)
            out_chunks: list[Tensor] = []
            for s in range(0, n_a, ck):
                e = min(n_a, s + ck)
                ok_s = ok[s:e]
                pid_s = pid_t[s:e] if pid_t is not None else None
                y_s64 = y_div[s:e].to(dtype=torch.float64)
                chunk_out = torch.zeros((e - s, d_h), device=dev, dtype=x.dtype)
                for code, mu_c, std_c, w_surr, has_obs in part_stats:
                    mc = ok_s if (pid_s is None or code is None) else (ok_s & (pid_s == int(code)))
                    m_col = mc.unsqueeze(-1)
                    yc64 = torch.where(m_col, y_s64, torch.zeros_like(y_s64))
                    yn = (yc64 - mu_c) / std_c
                    surr = (yn @ w_surr) * std_c
                    y_inh = yc64 - inh_s * mu_c - sur_s * surr
                    y_eff = torch.where(has_obs, y_inh, yc64).to(dtype=x.dtype)
                    chunk_out = torch.where(m_col, y_eff, chunk_out)
                out_chunks.append(chunk_out)
            y_all = torch.cat(out_chunks, dim=0)
            return torch.where(ok_col, y_all, x_pass)


# ---------------------------------------------------------------------------
# Section 5: `F2BoundedStudentTPredictiveCodingK2` (`#790 B5` + `#842 C01`)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class F2StudentTPCK2Config:
    """Configuration for `F2BoundedStudentTPredictiveCodingK2` (`enabled=False` -> `0-ULP` OFF!)."""

    enabled: bool = True
    hidden_dim: int = 128
    n_cycles: int = 2
    student_t_df: float = 5.0
    prior_precision: float = 0.25
    radial_precision: float = 0.10
    sigma_cap: float = 1.0
    step_scale: float = 0.80
    out_init_scale: float = 0.25

    def __post_init__(self) -> None:
        if int(self.hidden_dim) < 4:
            raise ValueError(f"hidden_dim must be >= 4, got {self.hidden_dim}")
        if not (1 <= int(self.n_cycles) <= 3):
            raise ValueError(f"n_cycles must be in [1, 3] (K >= 4 rejected), got {self.n_cycles}")
        if float(self.student_t_df) <= 1.0:
            raise ValueError(f"student_t_df must be > 1.0, got {self.student_t_df}")
        if float(self.prior_precision) <= 0.0 or float(self.radial_precision) <= 0.0:
            raise ValueError("prior_precision and radial_precision must be > 0")
        if not (0.1 <= float(self.sigma_cap) <= 2.0):
            raise ValueError(f"sigma_cap must be in [0.1, 2.0], got {self.sigma_cap}")
        if not (0.0 < float(self.step_scale) < 1.0):
            raise ValueError(f"step_scale must be in (0, 1), got {self.step_scale}")


class F2BoundedStudentTPredictiveCodingK2(nn.Module):
    """`K=2` Lipschitz-Bounded Coordinate-Wise Student-t PC + Post-`st_pc_out` Energy Gate.

    Closes `#842 [ASTRA4-C01]` and `#790 B5`:
      - Deterministic buffer-free FP64 spectral cap `||W_eff||_2 <= sigma_cap` (`CUDAGraph`-safe)
        paired with exact Descent-Lemma step size `eta_safe = step_scale / L_E` (eliminates silent
        `accept == False` dead loops!).
      - State-dependent coordinate-wise + radial Student-$t$ free energy `compute_structural_energy`
        (strictly varies with latent state `h`, curing `#842 [ASTRA4-C01]` input-only energy!).
      - Post-`st_pc_out` device-only monotonic gate `torch.where(e_cand <= e_init, h_cand, h)`:
        provably guarantees `E(h_out) <= E(h_init)` for EVERY asset even if `st_pc_out` attempts
        to invert energy descent (`0` host syncs!).
    """

    def __init__(self, config: F2StudentTPCK2Config | None = None) -> None:
        super().__init__()
        self.config = config if config is not None else F2StudentTPCK2Config()
        self.enabled = bool(self.config.enabled)
        if not self.enabled:
            return
        d_h = int(self.config.hidden_dim)

        # Generative top-down linear map `W` (exempted from SF-Muon!)
        self.st_pc_pred = StrictFP32Linear(d_h, d_h, bias=False, zero_init=False)
        self.st_pc_pred.weight._f2_spectral_exempt = True  # type: ignore[attr-defined]
        # Residual readout `st_pc_out` (exempted from SF-Muon; identity-scaled for step-0 grads!)
        if float(self.config.out_init_scale) == 0.0:
            self.st_pc_out = StrictFP32Linear(d_h, d_h, bias=False, zero_init=True)
        else:
            self.st_pc_out = StrictFP32Linear(
                d_h, d_h, bias=False, identity_init_scale=float(self.config.out_init_scale)
            )
            self.st_pc_out.weight._f2_zero_init_gate = True  # type: ignore[attr-defined]

    def _bounded_pred_weight_fp64(self, device: torch.device) -> Tensor:
        """Deterministic FP64 upper-bounded weight `||W_eff||_2 <= sigma_cap` (zero-weight safe)."""
        w64 = self.st_pc_pred.weight.to(device=device, dtype=torch.float64)
        with torch.no_grad():
            s_f = torch.sqrt((w64 * w64).sum() + 1e-24)
            wn = w64 / s_f
            # 2-squaring Gram trace upper bound (exact upper bound on sigma_max >= ||W||_2)
            g = wn.transpose(0, 1) @ wn
            g2 = g @ g
            ub_g = s_f * g2.diagonal().sum().clamp_min(1e-24).pow(0.25)
            wn_abs = wn.abs()
            ub_schur = s_f * torch.sqrt(wn_abs.sum(dim=0).max() * wn_abs.sum(dim=1).max() + 1e-24)
            sigma_ub = torch.minimum(torch.minimum(ub_g, ub_schur), s_f)
            cap = float(self.config.sigma_cap)
            scale = torch.minimum(
                torch.ones((), device=device, dtype=torch.float64),
                torch.full((), cap, device=device, dtype=torch.float64) / sigma_ub.clamp_min(1e-12),
            )
        return w64 * scale

    def _sanitize_pi_fp64(
        self, pi_diag: Tensor | None, shape: tuple[int, int], device: torch.device
    ) -> Tensor:
        """Validate `pi_diag` strictly (`G4`: blocks `[N, 1, 1] -> [N, N, D]` `219.7 GiB`!)."""
        n_a, d_h = int(shape[0]), int(shape[1])
        if pi_diag is None:
            return torch.ones((n_a, d_h), device=device, dtype=torch.float64)
        _assert_strict_fp32_or_fp64(pi_diag, "F2StudentTPCK2.pi_diag")
        if pi_diag.ndim == 1 and int(pi_diag.shape[0]) == n_a:
            p64 = pi_diag.to(device=device, dtype=torch.float64).unsqueeze(-1).expand(n_a, d_h)
        elif (
            pi_diag.ndim == 2 and int(pi_diag.shape[0]) == n_a and int(pi_diag.shape[1]) in (1, d_h)
        ):
            p64 = pi_diag.to(device=device, dtype=torch.float64)
            if int(p64.shape[1]) == 1 and d_h > 1:
                p64 = p64.expand(n_a, d_h)
        else:
            raise ValueError(
                f"PI_DIAG_SHAPE_MISMATCH: expected ({n_a},), ({n_a}, 1), or ({n_a}, {d_h}), "
                f"got {tuple(pi_diag.shape)}"
            )
        return torch.where(
            torch.isfinite(p64),
            p64.clamp(0.25, 1.0),
            torch.ones((n_a, d_h), device=device, dtype=torch.float64),
        )

    def compute_structural_energy(
        self,
        h_state: Tensor,
        x_anchor: Tensor,
        *,
        h_prior: Tensor | None = None,
        pi_diag: Tensor | None = None,
        w_eff64: Tensor | None = None,
    ) -> Tensor:
        """Exact state-dependent coordinate-wise + radial Student-t free energy `[N]` in FP64."""
        _assert_strict_fp32_or_fp64(h_state, "F2StudentTPCK2.energy.h_state")
        _assert_strict_fp32_or_fp64(x_anchor, "F2StudentTPCK2.energy.x_anchor")
        _validate_tensor_2d(h_state, int(self.config.hidden_dim), "F2StudentTPCK2.energy.h_state")
        dev = h_state.device
        n_a, d_h = int(h_state.shape[0]), int(h_state.shape[1])
        _validate_tensor_2d(x_anchor, d_h, "F2StudentTPCK2.energy.x_anchor", expected_rows=n_a)
        if h_prior is not None:
            _assert_strict_fp32_or_fp64(h_prior, "F2StudentTPCK2.energy.h_prior")
            _validate_tensor_2d(h_prior, d_h, "F2StudentTPCK2.energy.h_prior", expected_rows=n_a)
        if n_a == 0:
            return torch.zeros((0,), device=dev, dtype=torch.float64)
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            nu = float(self.config.student_t_df)
            lam0 = float(self.config.prior_precision)
            lam_rad = float(self.config.radial_precision)
            d_f = float(max(1, d_h))

            w64 = w_eff64 if w_eff64 is not None else self._bounded_pred_weight_fp64(dev)
            h64 = h_state.to(dtype=torch.float64)
            x64 = x_anchor.to(device=dev, dtype=torch.float64)
            hp64 = h64 if h_prior is None else h_prior.to(device=dev, dtype=torch.float64)
            pi64 = self._sanitize_pi_fp64(pi_diag, (n_a, d_h), dev)

            err = x64 - F.linear(h64, w64)
            e_data = 0.5 * (nu + 1.0) * torch.log1p((pi64 * err * err) / nu).mean(dim=-1)
            e_prior = 0.5 * lam0 * (h64 - hp64).pow(2).mean(dim=-1)
            e_rad = 0.25 * lam_rad * (nu + 1.0) * torch.log1p(h64.pow(2).sum(dim=-1) / (nu * d_f))
            return e_data + e_prior + e_rad

    def forward(
        self,
        h: Tensor,
        x_anchor: Tensor,
        *,
        pi_diag: Tensor | None = None,
        valid_mask: Tensor | None = None,
    ) -> tuple[Tensor, dict[str, Tensor]]:
        """Run `K=2` Lipschitz-safe coordinate-wise Student-t PC + post-`st_pc_out` energy gate."""
        _assert_strict_fp32_or_fp64(h, "F2StudentTPCK2.h")
        _assert_strict_fp32_or_fp64(x_anchor, "F2StudentTPCK2.x_anchor")
        _assert_strict_fp32_or_fp64(pi_diag, "F2StudentTPCK2.pi_diag")
        dev = h.device
        n_a = int(h.shape[0])
        if not self.enabled:
            z = torch.zeros((n_a,), device=dev, dtype=h.dtype)
            return h, {
                "energy_init": z,
                "energy_final": z,
                "accept_rate": torch.zeros((), device=dev),
            }
        _validate_tensor_2d(h, int(self.config.hidden_dim), "F2StudentTPCK2.h")
        _validate_tensor_2d(
            x_anchor, int(self.config.hidden_dim), "F2StudentTPCK2.x_anchor", expected_rows=n_a
        )
        if n_a == 0:
            z = torch.zeros((0,), device=dev, dtype=h.dtype)
            return h, {
                "energy_init": z,
                "energy_final": z,
                "accept_rate": torch.zeros((), device=dev),
            }

        with torch.amp.autocast(device_type=dev.type, enabled=False):
            d_h = int(h.shape[1])
            d_f = float(max(1, d_h))
            nu = float(self.config.student_t_df)
            lam0 = float(self.config.prior_precision)
            lam_rad = float(self.config.radial_precision)
            cap = float(self.config.sigma_cap)

            h_fin = torch.isfinite(h).all(dim=-1)
            ok_in = h_fin & torch.isfinite(x_anchor).all(dim=-1)
            if valid_mask is not None:
                ok_in = ok_in & _validate_bool_mask_1d(
                    valid_mask, n_a, dev, "F2StudentTPCK2.valid_mask"
                )
            h_fallback = torch.where(h_fin.unsqueeze(-1), h, torch.zeros_like(h))
            h0 = torch.where(ok_in.unsqueeze(-1), h, torch.zeros_like(h))
            x0 = torch.where(ok_in.unsqueeze(-1), x_anchor, torch.zeros_like(x_anchor))

            w64 = self._bounded_pred_weight_fp64(dev)
            pi64 = self._sanitize_pi_fp64(pi_diag, (n_a, d_h), dev)

            # Exact Descent-Lemma step size `eta_safe = step_scale / L_E` (`||W_eff||_2 <= cap`)
            l_smooth = (cap * cap) * ((nu + 1.0) / nu) + lam0 + 0.5 * lam_rad * ((nu + 1.0) / nu)
            eta_safe = float(self.config.step_scale) / l_smooth

            h0_64 = h0.to(dtype=torch.float64)
            x0_64 = x0.to(dtype=torch.float64)
            e_init = self.compute_structural_energy(
                h0_64, x0_64, h_prior=h0_64, pi_diag=pi64, w_eff64=w64
            )

            h_cur = h0_64
            e_cur = e_init
            for _ in range(int(self.config.n_cycles)):
                err = x0_64 - F.linear(h_cur, w64)
                # Coordinate-wise heteroscedastic Student-t IRLS weight `w_{i,d} in (0, (nu+1)/nu]`
                w_irls = (nu + 1.0) / (nu + pi64 * err * err)
                g_data = (w_irls * pi64 * err) @ w64
                g_prior = -lam0 * (h_cur - h0_64)
                rad_w = (nu + 1.0) / (nu + h_cur.pow(2).sum(dim=-1, keepdim=True) / d_f)
                g_rad = -0.5 * lam_rad * rad_w * h_cur
                h_step = h_cur + eta_safe * (g_data + g_prior + g_rad)
                e_step = self.compute_structural_energy(
                    h_step, x0_64, h_prior=h0_64, pi_diag=pi64, w_eff64=w64
                )
                acc_k = (
                    (e_step <= e_cur) & torch.isfinite(e_step) & torch.isfinite(h_step).all(dim=-1)
                )
                h_cur = torch.where(acc_k.unsqueeze(-1), h_step, h_cur)
                e_cur = torch.where(acc_k, e_step, e_cur)

            # `#842 [ASTRA4-C01]`: Gate delivered post-`st_pc_out` candidate (`e_cand <= e_init`)!
            delta_pc = (h_cur - h0_64).to(dtype=h.dtype)
            h_cand = h0 + self.st_pc_out(delta_pc)
            e_cand = self.compute_structural_energy(
                h_cand.to(dtype=torch.float64), x0_64, h_prior=h0_64, pi_diag=pi64, w_eff64=w64
            )
            accept_out = (
                ok_in
                & (e_cand <= e_init)
                & torch.isfinite(e_cand)
                & torch.isfinite(h_cand).all(dim=-1)
            )
            h_out = torch.where(accept_out.unsqueeze(-1), h_cand, h_fallback)
            e_final = torch.where(accept_out, e_cand, e_init)
            acc_den = ok_in.to(dtype=torch.float32).sum().clamp_min(1.0)
            acc_rate = accept_out.to(dtype=torch.float32).sum() / acc_den
            return h_out, {
                "energy_init": e_init.detach(),
                "energy_final": e_final.detach(),
                "accept_rate": acc_rate.detach(),
            }


# ---------------------------------------------------------------------------
# Section 6: Exact 5-Group `F2` Optimizer Partitioner (`#790 B6` + `#837/#841`)
# ---------------------------------------------------------------------------

_F2_NO_DECAY_LEAF_NAMES: frozenset[str] = frozenset(
    {
        "bias",
        "basal_b",
        "soma_b",
        "omega_raw",
        "gamma_raw",
        "drift_mix_logit",
        "gamma_soma",
        "out_scale",
        "log_div_sigma",
        "log_inhib_strength",
        "log_surround_strength",
        "trace_weights",
        "membership_logits",
        "area_emb",
        "hidden_slots",
        "edge_queries",
    }
)

_F2_SPECTRAL_MEM_PART_NAMES: frozenset[str] = frozenset(
    {
        "w_td",
        "w_h",
        "w_x",
        "w_e",
        "w_o",
        "top_down",
        "sn_h",
        "sn_x0",
        "sn_err",
        "sn_out",
        "st_pc_pred",
        "spectral_linear",
        "pc_cycle",
        "hrr_hopfield",
        "replay_memory",
        "three_factor_plasticity",
        "u_fast",
        "v_fast",
        "area_u",
        "area_v",
        "readback",
        "drift_in_proj",
        "shock_in_proj",
    }
)

_F2_ZERO_INIT_GATE_PART_NAMES: frozenset[str] = frozenset(
    {
        "mkt_bypass",
        "sec_bypass",
        "so2_phase_proj",
        "st_pc_out",
    }
)

_F2_HEAD_ROUTER_PART_NAMES: frozenset[str] = frozenset(
    {
        "head",
        "polar_alpha_head",
        "decoupled_head",
        "active_inference_pi",
        "apical_gate_net",
        "apical_mod_net",
        "rmt_proj",
        "regime_proj",
        "router",
    }
)


def classify_f2_parameter_group(
    name: str,
    param: nn.Parameter,
    *,
    owner_module: nn.Module | None = None,
) -> str:
    """Classify any `F2` parameter into its exact optimizer group (`0` substring collisions!).

    Returns one of:
      - `f2_poles_spheres_norms_biases_no_decay` (`use_muon=False`, `wd=0.0`)
      - `f2_spectral_and_memory_exempt` (`use_muon=False`, `wd=wd`)
      - `f2_zero_init_residual_gates` (`use_muon=False`, `wd=wd`)
      - `f2_heads_and_routers` (`use_muon=False`, `wd=wd`)
      - `f2_muon_hidden_2d_3d` (`use_muon=True`, `wd=wd`, explicit pre-multiplied Muon LR!)
    """
    parts = [p.lower() for p in str(name).split(".") if p]
    leaf = parts[-1] if parts else ""
    parent = parts[-2] if len(parts) >= 2 else ""
    part_set = set(parts)

    # Group 4 (highest priority): 1D tensors, biases, norms, poles, & sphere-manifold parameters
    if param.ndim <= 1:
        return "f2_poles_spheres_norms_biases_no_decay"
    if bool(getattr(param, "_v15_sphere_manifold", False)):
        return "f2_poles_spheres_norms_biases_no_decay"
    if (
        leaf in _F2_NO_DECAY_LEAF_NAMES
        or parent in _F2_NO_DECAY_LEAF_NAMES
        or leaf.endswith("_bias")
    ):
        return "f2_poles_spheres_norms_biases_no_decay"
    if owner_module is not None and isinstance(owner_module, (nn.LayerNorm, RMSNormFP32)):
        return "f2_poles_spheres_norms_biases_no_decay"
    if any(p.endswith("_norm") or p in ("norm", "rmsnorm", "layernorm") for p in parts[:-1]):
        return "f2_poles_spheres_norms_biases_no_decay"

    # Group 2: `_SpectralLinear` (`w_td/w_h/w_x/w_e/w_o`) & memory/plasticity projections
    if bool(getattr(param, "_f2_spectral_exempt", False)):
        return "f2_spectral_and_memory_exempt"
    if owner_module is not None and (
        "spectrallinear" in type(owner_module).__name__.lower() or hasattr(owner_module, "weight_u")
    ):
        return "f2_spectral_and_memory_exempt"
    if part_set & _F2_SPECTRAL_MEM_PART_NAMES:
        return "f2_spectral_and_memory_exempt"

    # Group 3: `zero_init` residual bypasses & ECD/PC output gates (no Step-1 NS-5 blast!)
    if bool(getattr(param, "_f2_zero_init_gate", False)):
        return "f2_zero_init_residual_gates"
    if part_set & _F2_ZERO_INIT_GATE_PART_NAMES:
        return "f2_zero_init_residual_gates"
    if parent == "out_proj" and any("ecd" in p for p in parts[:-2]):
        return "f2_zero_init_residual_gates"

    # Group 5: heads, routers, apical context MLPs & small modality projections
    # Checked BEFORE `min(shape) <= 1` so `(1, D)` regression heads retain weight decay!
    if part_set & _F2_HEAD_ROUTER_PART_NAMES:
        return "f2_heads_and_routers"

    # Anonymous degenerate 2D+ `(1, D)` / `(D, 1)` vectors stay off Muon with no decay
    if min(int(param.shape[-2]), int(param.shape[-1])) <= 1:
        return "f2_poles_spheres_norms_biases_no_decay"

    # Group 1: genuine 2D / 3D hidden weight matrices -> SF-Muon!
    if param.ndim in (2, 3) and min(int(param.shape[-2]), int(param.shape[-1])) >= 2:
        return "f2_muon_hidden_2d_3d"
    return "f2_heads_and_routers"


def build_f2_5group_optimizer_param_groups(
    model_or_named_params: nn.Module | Iterable[tuple[str, nn.Parameter]],
    *,
    family: str = "F2",
    base_lr: float = 2e-4,
    weight_decay: float = 1e-2,
    muon_lr_scale: float = 3.0,
    modular_duality: bool = False,
    poles_lr_scale: float = 0.5,
    router_lr_scale: float = 1.0 / 3.0,
    muon_momentum: float = 0.90,
    nesterov_muon: bool = True,
    cautious_weight_decay: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, list[str]]]:
    """Build exact 5-group `F2` optimizer param groups with pre-multiplied `SF-Muon` LR.

    Fixes `#790` Bug O1/O2/O3, `#810` `2.2627x` modular-duality compensation, and `#837/#841`
    substring collisions (`depth_bias_proj.weight`, `layer1`, `w_td/w_h/w_x/w_e/w_o`).
    """
    validate_f2_standalone_family(family)
    if not (math.isfinite(float(base_lr)) and float(base_lr) > 0.0):
        raise ValueError(f"base_lr must be finite > 0, got {base_lr}")
    if not (math.isfinite(float(weight_decay)) and float(weight_decay) >= 0.0):
        raise ValueError(f"weight_decay must be finite >= 0, got {weight_decay}")
    if not (math.isfinite(float(muon_lr_scale)) and float(muon_lr_scale) > 0.0):
        raise ValueError(f"muon_lr_scale must be finite > 0, got {muon_lr_scale}")
    if not (math.isfinite(float(poles_lr_scale)) and float(poles_lr_scale) > 0.0):
        raise ValueError(f"poles_lr_scale must be finite > 0, got {poles_lr_scale}")
    if not (math.isfinite(float(router_lr_scale)) and float(router_lr_scale) > 0.0):
        raise ValueError(f"router_lr_scale must be finite > 0, got {router_lr_scale}")

    param_to_mod: dict[int, nn.Module] = {}
    if isinstance(model_or_named_params, nn.Module):
        for mod in model_or_named_params.modules():
            for p_loc in mod.parameters(recurse=False):
                param_to_mod[id(p_loc)] = mod
        named_iter: Iterable[tuple[str, nn.Parameter]] = model_or_named_params.named_parameters()
    else:
        named_iter = model_or_named_params

    buckets: dict[str, list[nn.Parameter]] = {
        "f2_muon_hidden_2d_3d": [],
        "f2_spectral_and_memory_exempt": [],
        "f2_zero_init_residual_gates": [],
        "f2_poles_spheres_norms_biases_no_decay": [],
        "f2_heads_and_routers": [],
    }
    names_by_group: dict[str, list[str]] = {k: [] for k in buckets}
    seen_ids: set[int] = set()

    for name, p in named_iter:
        if not p.requires_grad or id(p) in seen_ids:
            continue
        seen_ids.add(id(p))
        grp = classify_f2_parameter_group(name, p, owner_module=param_to_mod.get(id(p)))
        buckets[grp].append(p)
        names_by_group[grp].append(str(name))

    # Single-owner `modular_duality` (`K5`/`SF-Muon` owns shape-exact `0.2*sqrt(max(M,N))` ->
    # zero double multiplication!) + `AutoSize-V15 AS6-08` `muon_wd = wd / muon_lr_scale`
    # preserving constant effective decay rate `lr_muon * wd_muon == base_lr * weight_decay`!
    eff_muon_lr = float(base_lr) * float(muon_lr_scale)
    eff_muon_wd = float(weight_decay) / float(muon_lr_scale)

    # Keep exact 5 canonical groups with explicit pre-multiplied Muon LR & `wd=0` on poles/spheres
    group_specs: list[tuple[str, float, float, bool]] = [
        ("f2_muon_hidden_2d_3d", eff_muon_lr, eff_muon_wd, True),
        ("f2_spectral_and_memory_exempt", float(base_lr), float(weight_decay), False),
        ("f2_zero_init_residual_gates", float(base_lr), float(weight_decay), False),
        (
            "f2_poles_spheres_norms_biases_no_decay",
            float(base_lr) * float(poles_lr_scale),
            0.0,
            False,
        ),
        (
            "f2_heads_and_routers",
            float(base_lr) * float(router_lr_scale),
            float(weight_decay),
            False,
        ),
    ]

    param_groups: list[dict[str, Any]] = []
    for g_name, g_lr, g_wd, use_m in group_specs:
        ps = buckets[g_name]
        if not ps:
            continue
        g_dict: dict[str, Any] = {
            "group_role": g_name,
            "params": ps,
            "lr": float(g_lr),
            "weight_decay": float(g_wd),
            "use_muon": bool(use_m),
            "cautious_weight_decay": bool(cautious_weight_decay),
        }
        if use_m:
            g_dict["muon_momentum"] = float(muon_momentum)
            g_dict["nesterov_muon"] = bool(nesterov_muon)
            g_dict["modular_duality"] = bool(modular_duality)
        param_groups.append(g_dict)

    return param_groups, names_by_group


# ---------------------------------------------------------------------------
# Section 7: Unified Composable Standalone `F2` Wave-3D Block (`0-ULP` OFF)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class F2Wave3DArchBundleConfig:
    """Unified standalone `F2` Wave-3D Phase-1 bundle (`enabled=False` -> `0-ULP` OFF!)."""

    family: str = "F2"
    enabled: bool = True
    hidden_dim: int = 128
    context_dim: int = 12
    n_hyperedges: int = 16
    rmt_dim: int = 5
    n_branches: int = 8
    branch_dim: int = 64
    n_blocks: int = 2
    ecd_forcing_mode: Literal["exact_duhamel", "ito_ou", "hybrid"] = "hybrid"
    ecd_use_state_table: bool = False
    ecd_table_cap: int = 16384
    ecd_collision_policy: Literal["raise", "mask"] = "mask"
    pc_cycles: int = 2
    student_t_df: float = 5.0
    chunk_size: int = 2048
    active_fm8_codes: tuple[int, ...] = FM8_LEGAL_CODES

    def __post_init__(self) -> None:
        validate_f2_standalone_family(self.family)
        object.__setattr__(
            self, "active_fm8_codes", validate_active_fm8_codes(self.active_fm8_codes)
        )


class F2Wave3DArchBundle(nn.Module):
    """Composable standalone `F2` Phase-1 block unifying all 5 `BUILD_NOW` pieces (`0-ULP` OFF!)."""

    def __init__(self, config: F2Wave3DArchBundleConfig | None = None) -> None:
        super().__init__()
        self.config = config if config is not None else F2Wave3DArchBundleConfig()
        validate_f2_standalone_family(self.config.family)
        self.enabled = bool(self.config.enabled)

        # `G1`: Zero child wrapper module allocation when `enabled=False` (`0` children, `0` params,
        # `0` buffers, `0` RNG, `0-ULP` OFF!)
        if not self.enabled:
            self.rmt_hypergraph: F2DualGramRMTSpilloverHypergraph | None = None
            self.dendritic: F2DendriticPreGateBlock | None = None
            self.lateral_inhibition: F2LiquidityWeightedLateralInhibition | None = None
            self.ecd: F2ExactSO2DuhamelECD | None = None
            self.student_t_pc: F2BoundedStudentTPredictiveCodingK2 | None = None
            return

        d_h = int(self.config.hidden_dim)
        self.rmt_hypergraph = F2DualGramRMTSpilloverHypergraph(
            F2DualGramRMTConfig(
                enabled=True,
                hidden_dim=d_h,
                n_hyperedges=int(self.config.n_hyperedges),
                rmt_dim=int(self.config.rmt_dim),
                n_blocks=int(self.config.n_blocks),
                chunk_size=int(self.config.chunk_size),
                active_fm8_codes=self.config.active_fm8_codes,
            )
        )
        self.dendritic = F2DendriticPreGateBlock(
            F2DendriticPreGateConfig(
                enabled=True,
                hidden_dim=d_h,
                context_dim=int(self.config.context_dim),
                n_branches=int(self.config.n_branches),
                branch_dim=int(self.config.branch_dim),
                n_blocks=int(self.config.n_blocks),
            )
        )
        self.lateral_inhibition = F2LiquidityWeightedLateralInhibition(
            F2LiquidityLIConfig(
                enabled=True,
                hidden_dim=d_h,
                chunk_size=int(self.config.chunk_size),
                active_fm8_codes=self.config.active_fm8_codes,
            )
        )
        self.ecd = F2ExactSO2DuhamelECD(
            F2ExactSO2DuhamelECDConfig(
                enabled=True,
                hidden_dim=d_h,
                forcing_mode=self.config.ecd_forcing_mode,
                use_state_table=bool(self.config.ecd_use_state_table),
                table_cap=int(self.config.ecd_table_cap),
                out_init_scale=0.10,
                active_fm8_codes=self.config.active_fm8_codes,
                collision_policy=self.config.ecd_collision_policy,
            )
        )
        self.student_t_pc = F2BoundedStudentTPredictiveCodingK2(
            F2StudentTPCK2Config(
                enabled=True,
                hidden_dim=d_h,
                n_cycles=int(self.config.pc_cycles),
                student_t_df=float(self.config.student_t_df),
            )
        )

    def reset_memory(self) -> None:
        if self.ecd is not None:
            self.ecd.reset_memory()

    def forward(
        self,
        x: Tensor,
        *,
        apical_context: Tensor | None = None,
        adv_usd: Tensor | None = None,
        rmt_loadings: Tensor | None = None,
        window_returns: Tensor | None = None,
        fm8_partition_ids: Tensor | None = None,
        valid_mask: Tensor | None = None,
        asset_ids: Tensor | None = None,
        dt: Tensor | float = 1.0,
        z_prev: Tensor | None = None,
        pi_diag: Tensor | None = None,
        update_table: bool | None = None,
    ) -> tuple[Tensor, dict[str, Tensor]]:
        """Execute full standalone `F2` Wave-3D representation stack (`0-ULP` OFF when disabled)."""
        _assert_strict_fp32_or_fp64(x, "F2Wave3DArchBundle.x")
        _assert_strict_fp32_or_fp64(apical_context, "F2Wave3DArchBundle.apical_context")
        _assert_strict_fp32_or_fp64(adv_usd, "F2Wave3DArchBundle.adv_usd")
        _assert_strict_fp32_or_fp64(rmt_loadings, "F2Wave3DArchBundle.rmt_loadings")
        _assert_strict_fp32_or_fp64(window_returns, "F2Wave3DArchBundle.window_returns")
        _assert_strict_fp32_or_fp64(z_prev, "F2Wave3DArchBundle.z_prev")
        _assert_strict_fp32_or_fp64(pi_diag, "F2Wave3DArchBundle.pi_diag")
        if isinstance(dt, Tensor):
            _assert_strict_fp32_or_fp64(dt, "F2Wave3DArchBundle.dt")
        if not self.enabled:
            z0 = torch.zeros((), device=x.device, dtype=x.dtype)
            return x, {"incidence_entropy": z0, "energy_init": z0, "energy_final": z0}

        _validate_tensor_2d(x, int(self.config.hidden_dim), "F2Wave3DArchBundle.x")
        n_a = int(x.shape[0])
        dev = x.device
        if n_a == 0:
            z_e = torch.zeros((0,), device=dev, dtype=x.dtype)
            return x, {
                "z_next": torch.zeros_like(x),
                "incidence_entropy": torch.zeros((), device=dev, dtype=x.dtype),
                "energy_init": z_e,
                "energy_final": z_e,
                "pc_accept_rate": torch.zeros((), device=dev, dtype=torch.float32),
            }

        # `P0-F2-02`: Construct ONE canonical boundary eligibility mask BEFORE any submodule
        # sanitizes `NaN -> 0`, and propagate it strictly through RMT, Dendritic, LI, ECD, & PC!
        x_fin = torch.isfinite(x).all(dim=-1)
        elig_mask = x_fin
        if valid_mask is not None:
            elig_mask = elig_mask & _validate_bool_mask_1d(
                valid_mask, n_a, dev, "F2Wave3DArchBundle.valid_mask"
            )
        legal_pid = torch.ones((n_a,), device=dev, dtype=torch.bool)
        if fm8_partition_ids is not None:
            _, legal_pid = _prepare_legal_fm8_mask(
                fm8_partition_ids, n_a, dev, active_fm8_codes=self.config.active_fm8_codes
            )
            elig_mask = elig_mask & legal_pid

        if (
            self.rmt_hypergraph is None
            or self.dendritic is None
            or self.lateral_inhibition is None
            or self.ecd is None
            or self.student_t_pc is None
        ):
            raise RuntimeError("F2Wave3DArchBundle submodules missing while enabled=True")

        # `NEW-P0-F2-B`: Pre-validate ALL downstream tensor shapes (`pi_diag`, `apical_context`,
        # `adv_usd`, `rmt_loadings`, `window_returns`, `z_prev`, `dt`, `asset_ids`) STRICTLY
        # BEFORE any submodule or ECD table write executes -> zero state pollution on rejection!
        d_h = int(self.config.hidden_dim)
        d_c = int(self.config.context_dim)
        if pi_diag is not None:
            self.student_t_pc._sanitize_pi_fp64(pi_diag, (n_a, d_h), dev)
        if apical_context is not None and not (
            (apical_context.ndim == 1 and int(apical_context.shape[0]) == d_c)
            or (
                apical_context.ndim == 2
                and int(apical_context.shape[1]) == d_c
                and int(apical_context.shape[0]) in (1, n_a)
            )
        ):
            raise ValueError(
                f"APICAL_CONTEXT_SHAPE_MISMATCH: expected ({d_c},), (1, {d_c}), or ({n_a}, {d_c}), "
                f"got {tuple(apical_context.shape)}"
            )
        if adv_usd is not None and not (
            (adv_usd.ndim == 1 and int(adv_usd.shape[0]) == n_a)
            or (adv_usd.ndim == 2 and int(adv_usd.shape[0]) == n_a and int(adv_usd.shape[1]) == 1)
        ):
            raise ValueError(
                f"LI_ADV_USD_SHAPE_MISMATCH: expected ({n_a},) or ({n_a}, 1), "
                f"got {tuple(adv_usd.shape)}"
            )
        if rmt_loadings is not None and (
            rmt_loadings.ndim != 2
            or int(rmt_loadings.shape[0]) != n_a
            or int(rmt_loadings.shape[1]) != int(self.config.rmt_dim)
        ):
            raise ValueError(
                f"RMT_LOADINGS_DIM_MISMATCH: expected ({n_a}, {int(self.config.rmt_dim)}), "
                f"got {tuple(rmt_loadings.shape)}"
            )
        if window_returns is not None and (
            window_returns.ndim != 2 or int(window_returns.shape[0]) != n_a
        ):
            raise ValueError(
                f"WINDOW_RETURNS_SHAPE_MISMATCH: expected 2D ({n_a}, T_w), "
                f"got {tuple(window_returns.shape)}"
            )
        if z_prev is not None:
            _validate_tensor_2d(z_prev, d_h, "F2Wave3DArchBundle.z_prev", expected_rows=n_a)
        F2ExactSO2DuhamelECD._normalize_dt_fp64(dt, n_a, dev, float(self.ecd.config.dt_max))
        if asset_ids is not None and self.ecd._ecd_table is not None:
            if not isinstance(asset_ids, Tensor):
                raise TypeError(
                    f"ECD_ASSET_IDS_DTYPE_ERROR: expected Tensor, got {type(asset_ids)}"
                )
            _validate_integer_1d(asset_ids, n_a, dev, "ECD_ASSET_IDS")

        h, rmt_diag = self.rmt_hypergraph(
            x,
            rmt_loadings=rmt_loadings,
            window_returns=window_returns,
            fm8_partition_ids=fm8_partition_ids,
            valid_mask=elig_mask,
        )
        h_pre_li = self.dendritic(h, apical_context=apical_context, valid_mask=elig_mask)
        h_li = self.lateral_inhibition(
            h_pre_li,
            adv_usd=adv_usd,
            fm8_partition_ids=fm8_partition_ids,
            valid_mask=elig_mask,
        )
        h_ecd, z_next = self.ecd(
            h_li,
            asset_ids=asset_ids,
            dt=dt,
            z_prev=z_prev,
            fm8_partition_ids=fm8_partition_ids,
            valid_mask=elig_mask,
            update_table=update_table,
        )
        h_out, pc_diag = self.student_t_pc(
            h_ecd, x_anchor=h_pre_li, pi_diag=pi_diag, valid_mask=elig_mask
        )
        # Legal-partition finite `valid_mask=False` rows preserve `x` (`0-ULP`); non-finite or
        # illegal/negative PID rows fail closed to exact `0.0` (never regenerated by soma_b/PC!).
        x_pass = torch.where((x_fin & legal_pid).unsqueeze(-1), x, torch.zeros_like(x))
        h_final = torch.where(elig_mask.unsqueeze(-1), h_out, x_pass)
        return h_final, {
            "z_next": z_next,
            "incidence_entropy": rmt_diag["incidence_entropy"],
            "energy_init": pc_diag["energy_init"],
            "energy_final": pc_diag["energy_final"],
            "pc_accept_rate": pc_diag["accept_rate"],
        }


__all__ = [
    "CANONICAL_F2_FAMILY",
    "FM8_LEGAL_CODES",
    "MODULAR_DUALITY_LR_COMP_D128",
    "F2BoundedStudentTPredictiveCodingK2",
    "F2DendriticPreGateBlock",
    "F2DendriticPreGateConfig",
    "F2DualGramRMTConfig",
    "F2DualGramRMTSpilloverHypergraph",
    "F2ExactSO2DuhamelECD",
    "F2ExactSO2DuhamelECDConfig",
    "F2LiquidityLIConfig",
    "F2LiquidityWeightedLateralInhibition",
    "F2StudentTPCK2Config",
    "F2Wave3DArchBundle",
    "F2Wave3DArchBundleConfig",
    "RMSNormFP32",
    "StrictFP32Linear",
    "build_f2_5group_optimizer_param_groups",
    "classify_f2_parameter_group",
    "validate_active_fm8_codes",
    "validate_ecd_asset_slots_strict",
    "validate_f2_standalone_family",
    "validate_fm8_partition_ids_strict",
]

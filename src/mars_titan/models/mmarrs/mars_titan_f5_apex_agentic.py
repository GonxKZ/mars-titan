"""Official 5th TFM Family (`F5_mars_titan_apex_agentic`): Unified 5-Pillar Apex Agentic Model.

Brand-new disjoint module (`mars_titan_f5_apex_agentic.py`) composing our verified zero-sync,
strict-FP32, `O(N)`-scalable (`N=6,000+`) pillars with ZERO code duplication and ZERO
double-routing collapse:

  Pillar 1 — 3 Causal TITANS Memories + `StudentTSpectralSurpriseGate`:
    Fast/Medium/Slow delta-erasure + causal consolidation + peer cold-start + unitary FHRR-PI
    (`MarsTitanThreeMemoryV3` `M7` core), gated by causal Student-t IRLS surprise weights that
    suppress 20-sigma outliers on `quality_weights`/`target_hint` while keeping `matured_error`
    strictly unscaled so crisis shock detectors are never blinded.

  Pillar 2 — Holographic Algebra + Sparse `SigmoidLossFreeFactorMoE` + Weight-Tied `K=2..3`
    Birkhoff `mHC` Loops + Google 3-way `Q/K/V` `DeepCrossAttention` + Polar-Orthogonalized
    `DiffInducedFactorCrossAttention` (`OrthogonalFactorBasisAdapter`) + `SO(2)` Unitary
    `CrossSectionalPhaseDemodulator`. (`DCA + mHC` stays STRICTLY on backbone depth/loop states!)

  Pillar 3 — Agentic Tool-Using Core (`CompactQuantToolAdapter` + Wave-6B
    `MarketAnalysisToolSuite` `T1..T6` + Online `GRPO-LOTO` Advantage Prior + Bayesian
    `PrecisionWeightedToolConsensus`): ZERO double-routing collapse because tool outputs are
    fused strictly via Bayesian precision consensus after backbone loops complete.

  Pillar 4 — Genuine Causal Test-Time Computing (`TTC`, 0 Lookahead):
    `EpistemicLoopSimplex` across `K` loops + causal `< t` online 3-memory test-time adaptation
    (`step_matured(..., keep_grad=False)` in `eval()`) + `CausalBestOfSTTCVerifier` generating
    `S=5` structured causal candidates verified by Wave-6B `PreTradeCounterfactualStressTool`
    (`T6`, 5 instantaneous shocks) & factor neutrality before emitting calibrated `alpha`,
    `epistemic_logvar`, and `epistemic_error`.

  Pillar 5 — Extreme 5-Modality Fusion (`MM3_full_cm_align_drop`) + `WhitenedOrthoAlphaHead`
    (QR-Orthogonal `TabM K=16..32` + $O(N R D)$ whitened landmarks) + `TailMonotonicRankLoss`
    + `CautiousOrthoGradOptimizerWrapper.from_mup` compatibility.
"""

from __future__ import annotations

import contextlib
import contextvars
import math
import sys
import threading
import weakref
from collections.abc import Iterable
from dataclasses import asdict, dataclass, fields, is_dataclass, replace
from typing import Any, Literal

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from mars_titan.models.mmarrs.carbon_verified_winners import (
    CautiousOrthoGradOptimizerWrapper,
    SigmoidLossFreeFactorMoE,
    WhitenedOrthoAlphaHead,
)
from mars_titan.models.mmarrs.extreme_noise_rejection_sota import (
    CausalOptimalSVShrinkage,
    CausalSignalNoiseVIB,
    DualPolarityNoiseDeadzoneLoss,
    OptimalSVShrinkageConfig,
    RegimeGatedCausalTTC,
    SignalNoiseVIBConfig,
    compute_dual_polarity_deadzone_terms,
)
from mars_titan.models.mmarrs.granular_heads import (
    DEFAULT_HORIZONS,
    DEFAULT_QUANTILES,
    MMARRSMultiTaskLoss,
)
from mars_titan.models.mmarrs.holonic_multiscale_holographic_sota import (
    HolonicMultiScaleConfig,
    MultiScaleHolonicPhaseTower,
)
from mars_titan.models.mmarrs.mars_titan_3mem_sota import (
    MarsTitan3MemConfig,
    MarsTitanThreeMemoryV3,
)
from mars_titan.models.mmarrs.massive_tool_arsenal_32_sota import (
    MassiveArsenal32Config,
    MassiveQuantToolArsenal32,
)
from mars_titan.models.mmarrs.multimodal_frontier_sota import (
    attach_multimodal_frontier_to_model,
)
from mars_titan.models.mmarrs.wave6_frontier_innovations_sota import (
    CrossSectionalPhaseDemodulator,
    EpistemicLoopSimplex,
    OrthogonalFactorBasisAdapter,
    PrecisionWeightedToolConsensus,
    TailMonotonicRankLoss,
    attach_student_t_surprise_gate,
)
from mars_titan.models.mmarrs.wave6_rl_innovations_sota import (
    MarketAnalysisToolSuite,
    PreTradeCounterfactualStressTool,
)

__all__ = [
    "F5_VARIANTS",
    "AgenticToolConsensusBlock",
    "CausalBestOfSTTCVerifier",
    "MarsTitanF5ApexAgentic",
    "MarsTitanF5Config",
    "build_f5_mup_optimizer",
    "build_mars_titan_f5_apex_agentic",
    "compute_f5_composite_loss",
    "f5_known_active_fm8_codes_context",
]

VALID_MARKETS: tuple[str, ...] = ("US", "CN", "CRYPTO")
_FM8_NUM_BUCKETS: int = 128
_FM8_LEGAL_CODES: tuple[int, ...] = (17, 18, 22, 23, 35, 38, 39, 52, 53)
_FM8_LEGAL_SET: frozenset[int] = frozenset(_FM8_LEGAL_CODES)
_FM8_LEGAL_CACHE: dict[torch.device, tuple[Tensor, Tensor]] = {}
_F5_KNOWN_ACTIVE_FM8_CODES: contextvars.ContextVar[tuple[tuple[int, ...], bool] | None] = (
    contextvars.ContextVar("_F5_KNOWN_ACTIVE_FM8_CODES", default=None)
)


@contextlib.contextmanager
def f5_known_active_fm8_codes_context(
    codes: Iterable[int] | None,
    *,
    pure_single_unmasked: bool = False,
) -> Any:
    """Zero-sync active `FM-8` partition hint from outer isolated forward dispatcher.

    Materializes and fail-closed validates ``codes`` eagerly into an immutable canonical
    ``tuple[int, ...]`` so single-pass iterators/generators never exhaust across calls and
    invalid codes/booleans are rejected immediately. ``pure_single_unmasked=True`` is an
    explicit opt-in contract asserting zero ``-1`` PAD rows and matching ``last_fm8_ids``.
    """
    if type(pure_single_unmasked) is not bool:
        raise TypeError(
            f"pure_single_unmasked must be strict bool, got {type(pure_single_unmasked).__name__}"
        )
    hint_val: tuple[tuple[int, ...], bool] | None
    if codes is None:
        if pure_single_unmasked:
            raise ValueError("pure_single_unmasked=True requires non-None single-code `codes`")
        hint_val = None
    else:
        if isinstance(codes, (str, bytes, Tensor)):
            raise TypeError(
                f"codes must be an iterable of int FM-8 partition codes, got {type(codes).__name__}"
            )
        try:
            raw_items = list(codes)
        except TypeError as exc:
            raise TypeError(
                f"codes must be an iterable of int FM-8 partition codes, got {type(codes).__name__}"
            ) from exc
        if len(raw_items) == 0:
            raise ValueError("codes in f5_known_active_fm8_codes_context must be non-empty")
        seen: set[int] = set()
        for item in raw_items:
            if isinstance(item, bool) or not isinstance(item, int):
                raise TypeError(
                    "FM-8 hint code must be strict int (not bool), "
                    f"got {item!r} ({type(item).__name__})"
                )
            c_i = int(item)
            if c_i not in _FM8_LEGAL_SET:
                raise ValueError(
                    f"ILLEGAL_FM8_PARTITION_ID in f5_known_active_fm8_codes_context: got {c_i}, "
                    f"allowed={_FM8_LEGAL_CODES}"
                )
            seen.add(c_i)
        norm_codes = tuple(c for c in _FM8_LEGAL_CODES if c in seen)
        if pure_single_unmasked and len(norm_codes) != 1:
            raise ValueError(
                f"pure_single_unmasked=True requires exactly 1 legal FM-8 code, got {norm_codes}"
            )
        hint_val = (norm_codes, pure_single_unmasked)
    tok = _F5_KNOWN_ACTIVE_FM8_CODES.set(hint_val)
    try:
        yield
    finally:
        _F5_KNOWN_ACTIVE_FM8_CODES.reset(tok)


def _extract_cpu_int_set_zero_sync(t: Tensor) -> set[int] | None:
    """Read signed integer codes from a plain CPU tensor via NumPy buffer protocol.

    Returns ``None`` on ``FakeTensor``, tensor subclasses, functorch wrappers, non-CPU devices,
    or unreadable views so callers fall back safely to ``_FM8_LEGAL_CODES`` with ``0``
    ``data_ptr()`` accesses, ``0`` warnings under ``-W error``, and ``0`` ATen host-sync ops.
    """
    if type(t) is not Tensor or t.device.type != "cpu":
        return None
    if (
        t.layout != torch.strided
        or t.is_conj()
        or t.is_neg()
        or bool(torch._C._functorch.is_functorch_wrapped_tensor(t))
    ):
        return None
    if t.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64):
        return None
    if int(t.numel()) == 0:
        return set()
    try:
        arr = np.asarray(t.detach())
    except (RuntimeError, TypeError, ValueError):
        return None
    return {int(v) for v in np.unique(arr)}


def _get_fm8_legal_tables(device: torch.device) -> tuple[Tensor, Tensor]:
    """Return cached `(codes_9 [9], lut_128 [128])` on `device` (0 syncs, 0 `torch.tensor`)."""
    cached = _FM8_LEGAL_CACHE.get(device)
    if cached is not None:
        return cached
    codes = torch.empty((len(_FM8_LEGAL_CODES),), dtype=torch.int64)
    lut = torch.zeros((_FM8_NUM_BUCKETS,), dtype=torch.int64)
    for idx, code in enumerate(_FM8_LEGAL_CODES):
        codes[idx] = int(code)
        lut[int(code)] = idx
    res = (codes.to(device=device), lut.to(device=device))
    _FM8_LEGAL_CACHE[device] = res
    return res


def _phase_demod_fm8_zero_sync(
    phase_demod: CrossSectionalPhaseDemodulator,
    h: Tensor,
    fm8_partition_ids: Tensor,
    *,
    single_part_legacy_parity: bool = False,
) -> tuple[Tensor, dict[str, Tensor]]:
    """Zero-sync 128-bucket `FM-8`-isolated SO(2) cross-sectional phase demodulation."""
    from .granular_heads import _prepare_fm8_buckets

    orig_dtype = h.dtype
    device = h.device
    cd = _calc_dtype(orig_dtype)
    n_assets = int(h.shape[0])
    if n_assets == 0:
        z0 = torch.zeros((), device=device, dtype=orig_dtype)
        return torch.zeros_like(h), dict(phase_coherence_mean=z0, demod_gate_mean=z0)

    _, valid_p, p_safe = _prepare_fm8_buckets(fm8_partition_ids, n_assets, device)
    hc = h.to(dtype=cd)
    fin_row = torch.isfinite(hc).all(dim=-1) & valid_p
    h_clean = torch.where(fin_row.unsqueeze(-1), hc, torch.zeros_like(hc))

    n_pairs = int(phase_demod.n_pairs)
    d_even = 2 * n_pairs
    z_pairs = h_clean[:, :d_even].view(n_assets, n_pairs, 2)
    re = z_pairs[:, :, 0]
    im = z_pairs[:, :, 1]

    mag_inv = torch.rsqrt(re * re + im * im + float(phase_demod.eps))
    re_hat = torch.where(fin_row.unsqueeze(-1), re * mag_inv, torch.zeros_like(re))
    im_hat = torch.where(fin_row.unsqueeze(-1), im * mag_inv, torch.zeros_like(im))

    w_row = fin_row.to(dtype=cd).unsqueeze(-1)
    idx_p = p_safe.unsqueeze(-1).expand(n_assets, n_pairs)
    sum_re = torch.zeros((_FM8_NUM_BUCKETS, n_pairs), device=device, dtype=cd)
    sum_im = torch.zeros((_FM8_NUM_BUCKETS, n_pairs), device=device, dtype=cd)
    cnt_b = torch.zeros((_FM8_NUM_BUCKETS, 1), device=device, dtype=cd)
    sum_re.scatter_add_(0, idx_p, re_hat)
    sum_im.scatter_add_(0, idx_p, im_hat)
    cnt_b.scatter_add_(0, p_safe.unsqueeze(-1), w_row)

    inv_n_b = 1.0 / cnt_b.clamp_min(1.0)
    c_re_b = sum_re * inv_n_b
    c_im_b = sum_im * inv_n_b
    r_sq_b = c_re_b * c_re_b + c_im_b * c_im_b
    coh_b = torch.sqrt(r_sq_b + float(phase_demod.eps))
    eps_u = 1e-16 if cd == torch.float64 else 1e-10
    u_denom = torch.sqrt(r_sq_b + eps_u)
    r_w = r_sq_b / (r_sq_b + eps_u)
    u_raw_re = r_w * (c_re_b / u_denom) + (1.0 - r_w)
    u_raw_im = r_w * (c_im_b / u_denom)
    u_norm_inv = torch.rsqrt(u_raw_re * u_raw_re + u_raw_im * u_raw_im + eps_u)
    u_re = (u_raw_re * u_norm_inv)[p_safe]
    u_im = (u_raw_im * u_norm_inv)[p_safe]
    coherence = coh_b[p_safe]
    has_pair_xsec = (cnt_b > 1.0)[p_safe]

    demod_re = re * u_re + im * u_im
    demod_im = im * u_re - re * u_im

    g_pair = torch.tanh(
        phase_demod.gamma.to(device=device, dtype=cd).unsqueeze(0)
        + phase_demod.coherence_scale.to(device=device, dtype=cd).unsqueeze(0) * coherence
    )
    g_eff = torch.where(has_pair_xsec, g_pair, torch.zeros_like(g_pair))
    out_re = re + g_eff * (demod_re - re)
    out_im = im + g_eff * (demod_im - im)
    out_even = torch.stack((out_re, out_im), dim=-1).view(n_assets, d_even)
    if d_even < int(h_clean.shape[1]):
        h_out = torch.cat((out_even, h_clean[:, d_even:]), dim=-1)
    else:
        h_out = out_even
    h_out = torch.where(valid_p.unsqueeze(-1), h_out, torch.zeros_like(h_out)).to(dtype=orig_dtype)
    coh_valid = torch.where(fin_row.unsqueeze(-1), coherence, torch.zeros_like(coherence))
    coh_mean = (coh_valid.mean(dim=-1).sum() / fin_row.to(dtype=cd).sum().clamp_min(1.0)).to(
        dtype=orig_dtype
    )
    gate_mean = (
        torch.where(fin_row.unsqueeze(-1), g_eff.abs(), torch.zeros_like(g_eff)).mean(dim=-1).sum()
        / fin_row.to(dtype=cd).sum().clamp_min(1.0)
    ).to(dtype=orig_dtype)
    if single_part_legacy_parity:
        p_single = valid_p.all() & (p_safe == p_safe[:1]).all()
        h_leg, d_leg = phase_demod(torch.where(p_single, h, torch.zeros_like(h)))
        h_out = torch.where(p_single, h_leg, h_out)
        coh_mean = torch.where(p_single, d_leg["phase_coherence_mean"], coh_mean)
        gate_mean = torch.where(p_single, d_leg["demod_gate_mean"], gate_mean)
    return h_out, dict(phase_coherence_mean=coh_mean, demod_gate_mean=gate_mean)


def _calc_dtype(dtype: torch.dtype) -> torch.dtype:
    return torch.float64 if dtype == torch.float64 else torch.float32


@contextlib.contextmanager
def _autocast_disabled(device: torch.device):
    if device.type in ("cuda", "cpu"):
        with torch.amp.autocast(device_type=device.type, enabled=False):
            yield
    else:
        yield


def _sanitize(x: Tensor, fill: float = 0.0, clip: float | None = None) -> Tensor:
    y = torch.where(torch.isfinite(x), x, torch.full_like(x, fill))
    if clip is not None:
        y = y.clamp(-clip, clip)
    return y


# ---------------------------------------------------------------------------
# Internal Pillar Bridges (Zero-Sync, Zero Code Duplication)
# ---------------------------------------------------------------------------


_F5_MOE_SCOPES: contextvars.ContextVar[dict[int, dict[str, Any]] | None] = contextvars.ContextVar(
    "f5_moe_scopes", default=None
)
_F5_HEAD_SCOPES: contextvars.ContextVar[dict[int, dict[str, Any]] | None] = contextvars.ContextVar(
    "f5_head_scopes", default=None
)
_F5_CKPT_RECOMP_SCOPES: weakref.WeakKeyDictionary[Any, dict[int, dict[str, Any]]] = (
    weakref.WeakKeyDictionary()
)
_F5_CKPT_LOCK = threading.Lock()


def _find_active_checkpoint_token() -> tuple[Any, bool, int | None] | None:
    """Return `(token, is_recomp, recomp_frame_id)` for active PyTorch checkpoint or `None`.

    Note: PyTorch's `torch.utils.checkpoint` exposes no public context token; this inspects
    `checkpoint.py` frames for both reentrant (`ctx`) and non-reentrant (`_CheckpointFrame`).
    """
    compiler_mod = getattr(torch, "compiler", None)
    if compiler_mod is not None and bool(compiler_mod.is_compiling()):
        return None
    frame = sys._getframe(1)
    recomp_fid: int | None = None
    try:
        while frame is not None:
            if frame.f_code.co_filename.endswith("checkpoint.py"):
                fn = frame.f_code.co_name
                loc = frame.f_locals
                if fn in ("recompute_fn", "unpack_hook", "backward") and recomp_fid is None:
                    recomp_fid = id(frame)
                if fn == "forward" and "ctx" in loc:
                    return loc["ctx"], False, None
                if fn == "backward" and "ctx" in loc:
                    return loc["ctx"], True, id(frame)
                cf = loc.get("frame")
                if cf is not None and type(cf).__name__ == "_CheckpointFrame":
                    is_rc = recomp_fid is not None or bool(getattr(cf, "forward_completed", False))
                    return cf, is_rc, (recomp_fid if is_rc else None)
                for val in loc.values():
                    if type(val).__name__ == "_CheckpointFrame":
                        is_rc = recomp_fid is not None or bool(
                            getattr(val, "forward_completed", False)
                        )
                        return val, is_rc, (recomp_fid if is_rc else None)
                    gi = getattr(val, "gi_frame", None)
                    if gi is not None:
                        for gv in gi.f_locals.values():
                            if type(gv).__name__ == "_CheckpointFrame":
                                is_rc = recomp_fid is not None or bool(
                                    getattr(gv, "forward_completed", False)
                                )
                                return gv, is_rc, (recomp_fid if is_rc else None)
                    gen_obj = getattr(val, "gen", None)
                    gi2 = getattr(gen_obj, "gi_frame", None) if gen_obj is not None else None
                    if gi2 is not None:
                        for gv in gi2.f_locals.values():
                            if type(gv).__name__ == "_CheckpointFrame":
                                is_rc = recomp_fid is not None or bool(
                                    getattr(gv, "forward_completed", False)
                                )
                                return gv, is_rc, (recomp_fid if is_rc else None)
            frame = frame.f_back
    finally:
        del frame
    return None


def _record_ckpt_payload(
    owner_id: int,
    payload: Any,
    scope: dict[str, Any],
    *,
    tok: Any | None = None,
) -> None:
    if tok is None:
        hit = _find_active_checkpoint_token()
        if hit is None or hit[1]:
            return
        tok = hit[0]
    try:
        with _F5_CKPT_LOCK:
            slot = _F5_CKPT_RECOMP_SCOPES.get(tok)
            if slot is None:
                slot = {}
                _F5_CKPT_RECOMP_SCOPES[tok] = slot
            entry = slot.get(owner_id)
            if entry is None:
                entry = {"items": [], "cursor": 0, "recomp_tag": None}
                slot[owner_id] = entry
            entry["items"].append(payload)
        scope["_ckpt_refs"].append(weakref.ref(tok))
    except TypeError:
        pass


def _lookup_ckpt_payload(
    owner_id: int,
    *,
    tok: Any | None = None,
    recomp_fid: int | None = None,
) -> tuple[bool, Any]:
    if tok is None:
        hit = _find_active_checkpoint_token()
        if hit is None:
            return False, None
        tok, _, recomp_fid = hit
    try:
        with _F5_CKPT_LOCK:
            slot = _F5_CKPT_RECOMP_SCOPES.get(tok)
            if slot is None:
                return False, None
            entry = slot.get(owner_id)
            if entry is None:
                return False, None
            items = entry["items"]
            if not items:
                return False, None
            if recomp_fid is not None and entry["recomp_tag"] != recomp_fid:
                entry["cursor"] = 0
                entry["recomp_tag"] = recomp_fid
            idx = entry["cursor"] % len(items)
            entry["cursor"] = idx + 1
            return True, items[idx]
    except TypeError:
        return False, None


def _clear_ckpt_refs(owner_id: int, refs: list[weakref.ReferenceType[Any]]) -> None:
    with _F5_CKPT_LOCK:
        for r in refs:
            tok = r()
            if tok is not None:
                slot = _F5_CKPT_RECOMP_SCOPES.get(tok)
                if slot is not None:
                    slot.pop(owner_id, None)


def _weak_ckpt_tok_ref() -> weakref.ReferenceType[Any] | None:
    hit = _find_active_checkpoint_token()
    if hit is None:
        return None
    try:
        return weakref.ref(hit[0])
    except TypeError:
        return None


class _F5MoETrunkWrapper(nn.Module):
    """Bridges single-arg `trunk_ffn(u)` in 3MEM loops to `SigmoidLossFreeFactorMoE`.

    Uses module-level `contextvars.ContextVar` (deepcopy/pickle safe) plus weak-keyed
    `torch.utils.checkpoint` frame snapshots (both `use_reentrant=False` and `True`) so live
    autograd tensors are NEVER pinned on `self` across normal returns, exceptions, or backward
    recomputations.
    """

    def __init__(self, moe: SigmoidLossFreeFactorMoE) -> None:
        super().__init__()
        self.moe = moe
        self._ctx_box: list[tuple[Tensor, Tensor | None, Tensor | None]] = []
        self._z_losses: list[Tensor] = []
        self._load_ratios: list[Tensor] = []

    @contextlib.contextmanager
    def step_scope(
        self,
        context: Tensor,
        exposures: Tensor | None,
        rmt_loadings: Tensor | None,
        *,
        update_buffers: bool = True,
    ):
        payload = (context, exposures, rmt_loadings)
        scope: dict[str, Any] = {
            "ctx": payload,
            "z_losses": [],
            "load_ratios": [],
            "expert_loads": [],
            "update_buffers": bool(update_buffers),
            "_ckpt_refs": [],
            "_enter_ckpt_ref": _weak_ckpt_tok_ref(),
        }
        prev = _F5_MOE_SCOPES.get()
        nxt = {} if prev is None else dict(prev)
        oid = id(self)
        nxt[oid] = scope
        token = _F5_MOE_SCOPES.set(nxt)
        try:
            yield scope
        except BaseException:
            _clear_ckpt_refs(oid, scope["_ckpt_refs"])
            raise
        finally:
            _F5_MOE_SCOPES.reset(token)
            scope["ctx"] = None
            scope["_ckpt_refs"].clear()

    def set_step_context(
        self,
        context: Tensor,
        exposures: Tensor | None,
        rmt_loadings: Tensor | None,
    ) -> None:
        self._ctx_box.clear()
        self._ctx_box.append((context, exposures, rmt_loadings))
        self._z_losses.clear()
        self._load_ratios.clear()

    def pop_diagnostics(self) -> tuple[list[Tensor], list[Tensor]]:
        zl = list(self._z_losses)
        lr = list(self._load_ratios)
        self._ctx_box.clear()
        self._z_losses.clear()
        self._load_ratios.clear()
        return zl, lr

    def forward(self, u: Tensor) -> Tensor:
        n_assets = int(u.shape[0])
        oid = id(self)
        smap = _F5_MOE_SCOPES.get()
        scope = smap.get(oid) if smap is not None else None
        ckpt_hit = _find_active_checkpoint_token()
        is_recomp = False
        pre_moe_bufs: tuple[Tensor, ...] | None = None
        if ckpt_hit is not None and ckpt_hit[1]:
            found_ckpt, ckpt_payload = _lookup_ckpt_payload(
                oid, tok=ckpt_hit[0], recomp_fid=ckpt_hit[2]
            )
            if found_ckpt and ckpt_payload is not None:
                is_recomp = True
                saved_ctx, saved_exp, saved_rmt, pre_moe_bufs = ckpt_payload
                enter_ref = scope.get("_enter_ckpt_ref") if scope is not None else None
                same_ckpt_scope = (
                    scope is not None
                    and scope.get("ctx") is not None
                    and enter_ref is not None
                    and enter_ref() is ckpt_hit[0]
                )
                if same_ckpt_scope and scope is not None:
                    ctx, exp, rmt = scope["ctx"]
                else:
                    ctx, exp, rmt = saved_ctx, saved_exp, saved_rmt
            elif scope is not None and scope.get("ctx") is not None:
                ctx, exp, rmt = scope["ctx"]
            elif self._ctx_box:
                ctx, exp, rmt = self._ctx_box[-1]
            else:
                ctx = torch.zeros((n_assets, self.moe.context_dim), device=u.device, dtype=u.dtype)
                exp, rmt = None, None
        elif scope is not None and scope.get("ctx") is not None:
            ctx, exp, rmt = scope["ctx"]
            if ckpt_hit is not None:
                _snap = tuple(b.detach().clone() for _, b in self.moe.named_buffers())
                _record_ckpt_payload(oid, (ctx, exp, rmt, _snap), scope, tok=ckpt_hit[0])
        else:
            found_ckpt, ckpt_payload = (
                _lookup_ckpt_payload(oid, tok=ckpt_hit[0], recomp_fid=ckpt_hit[2])
                if ckpt_hit is not None
                else (False, None)
            )
            if found_ckpt and ckpt_payload is not None:
                is_recomp = True
                ctx, exp, rmt, pre_moe_bufs = ckpt_payload
            elif self._ctx_box:
                ctx, exp, rmt = self._ctx_box[-1]
            else:
                ctx = torch.zeros((n_assets, self.moe.context_dim), device=u.device, dtype=u.dtype)
                exp, rmt = None, None
        if is_recomp and pre_moe_bufs is not None:
            _post_bufs = [(b, b.detach().clone()) for _, b in self.moe.named_buffers()]
            with torch.no_grad():
                for (_b, _), _pre in zip(_post_bufs, pre_moe_bufs, strict=True):
                    _b.copy_(_pre)
            try:
                y, diag = self.moe(u, context=ctx, exposures=exp, rmt_loadings=rmt, residual=False)
            finally:
                with torch.no_grad():
                    for _b, _post in _post_bufs:
                        _b.copy_(_post)
        else:
            y, diag = self.moe(u, context=ctx, exposures=exp, rmt_loadings=rmt, residual=False)
        scope_upd = True if scope is None else bool(scope.get("update_buffers", True))
        if scope is not None and not is_recomp:
            scope["z_losses"].append(diag["router_z_loss"])
            scope["load_ratios"].append(diag["load_max_min_ratio"])
            scope["expert_loads"].append(diag["expert_loads"].detach())
        elif not is_recomp and self._ctx_box:
            self._z_losses.append(diag["router_z_loss"])
            self._load_ratios.append(diag["load_max_min_ratio"])
        if self.training and not is_recomp and scope_upd:
            self.moe.update_balance_bias(diag["expert_loads"])
        return y


class _F5TabMMiniHead(nn.Module):
    """Component 4: Strict-FP32 2-layer rank-1 TabM-mini (`K=4`, `d_m=48`) BatchEnsemble head.

    Exact parameter budget (`K=4, d_m=48, n_h=6`):
      - `D=96`:  `5,904` params (`< 8,000`)
      - `D=128`: `7,568` params (`< 8,000`)
    100% row-wise (`0-ULP` FM-8 isolated via `_fm8_demean_zero_sync`), zero host syncs,
    emitting `tabm_mini_members [N, K, n_h]`, `alpha [N, n_h]`, and free unbiased FP64
    `tabm_epistemic_std [N, n_h]`.
    """

    def __init__(
        self,
        hidden_dim: int,
        n_horizons: int,
        *,
        k: int = 4,
        bottleneck: int = 48,
    ) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.n_horizons = int(n_horizons)
        self.k = max(2, int(k))
        self.bottleneck = max(4, int(bottleneck))

        self.w1 = nn.Parameter(torch.empty(self.bottleneck, self.hidden_dim, dtype=torch.float32))
        self.r1 = nn.Parameter(torch.empty(self.k, self.hidden_dim, dtype=torch.float32))
        self.s1 = nn.Parameter(torch.ones(self.k, self.bottleneck, dtype=torch.float32))
        self.b1 = nn.Parameter(torch.zeros(self.k, self.bottleneck, dtype=torch.float32))

        self.w2 = nn.Parameter(torch.empty(self.n_horizons, self.bottleneck, dtype=torch.float32))
        self.r2 = nn.Parameter(torch.empty(self.k, self.bottleneck, dtype=torch.float32))
        self.s2 = nn.Parameter(torch.ones(self.k, self.n_horizons, dtype=torch.float32))
        self.b2 = nn.Parameter(torch.zeros(self.k, self.n_horizons, dtype=torch.float32))

        nn.init.kaiming_uniform_(self.w1, a=math.sqrt(5.0))
        nn.init.normal_(self.w2, mean=0.0, std=0.02)
        with torch.no_grad():
            self.r1.normal_(mean=1.0, std=0.15)
            self.r2.normal_(mean=1.0, std=0.15)

    def forward(
        self,
        h: Tensor,
        *,
        fm8_partition_ids: Tensor | None = None,
        single_part_legacy_parity: bool = False,
    ) -> tuple[Tensor, Tensor, Tensor]:
        if h.dtype not in (torch.float32, torch.float64):
            raise TypeError(
                f"STRICT_FP32_POLICY_VIOLATION (#1934): _F5TabMMiniHead rejects {h.dtype}"
            )
        device, orig_dtype = h.device, h.dtype
        n_assets = int(h.shape[0])
        if n_assets == 0:
            z_a = torch.zeros((0, self.n_horizons), device=device, dtype=orig_dtype)
            z_m = torch.zeros((0, self.k, self.n_horizons), device=device, dtype=orig_dtype)
            return z_a, z_m, z_a

        from .granular_heads import _fm8_demean_zero_sync, _prepare_fm8_buckets

        vp: Tensor | None = None
        h_in = h
        if fm8_partition_ids is not None:
            _, vp, _ = _prepare_fm8_buckets(fm8_partition_ids, n_assets, device)
            h_in = torch.where(vp.unsqueeze(-1) & torch.isfinite(h), h, torch.zeros_like(h))
        else:
            h_in = torch.where(torch.isfinite(h), h, torch.zeros_like(h))

        # Parameter-free row-wise RMS normalization (0 extra params, 0-ULP FM-8 isolated)
        rms = torch.sqrt(h_in.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        hn = h_in / rms
        if vp is not None:
            hn = torch.where(vp.unsqueeze(-1), hn, torch.zeros_like(hn))

        w1 = self.w1.to(device=device, dtype=orig_dtype)
        r1 = self.r1.to(device=device, dtype=orig_dtype)
        s1 = self.s1.to(device=device, dtype=orig_dtype)
        b1 = self.b1.to(device=device, dtype=orig_dtype)
        w2 = self.w2.to(device=device, dtype=orig_dtype)
        r2 = self.r2.to(device=device, dtype=orig_dtype)
        s2 = self.s2.to(device=device, dtype=orig_dtype)
        b2 = self.b2.to(device=device, dtype=orig_dtype)

        x_k = hn.unsqueeze(1).expand(-1, self.k, -1)  # [N, K, D] zero-copy view
        h_k = F.silu(F.linear(x_k * r1.unsqueeze(0), w1, None) * s1.unsqueeze(0) + b1.unsqueeze(0))
        raw_k = F.linear(h_k * r2.unsqueeze(0), w2, None) * s2.unsqueeze(0) + b2.unsqueeze(0)

        if fm8_partition_ids is not None:
            alpha_members = _fm8_demean_zero_sync(
                raw_k,
                fm8_partition_ids,
                single_part_legacy_parity=single_part_legacy_parity,
            )
            if vp is not None:
                alpha_members = torch.where(
                    vp.view(n_assets, 1, 1), alpha_members, torch.zeros_like(alpha_members)
                )
        elif n_assets > 1:
            alpha_members = raw_k - raw_k.mean(dim=0, keepdim=True)
        else:
            alpha_members = raw_k

        alpha_mean = alpha_members.mean(dim=1)  # [N, n_h]
        am64 = alpha_members.to(dtype=torch.float64)
        epist_var = (am64 - am64.mean(dim=1, keepdim=True)).pow(2).sum(dim=1) / float(
            max(self.k - 1, 1)
        )
        tabm_epistemic_std = torch.sqrt(epist_var + 1e-12).to(dtype=orig_dtype)
        if vp is not None:
            tabm_epistemic_std = torch.where(
                vp.unsqueeze(-1), tabm_epistemic_std, torch.zeros_like(tabm_epistemic_std)
            )
        return alpha_mean, alpha_members, tabm_epistemic_std


class _F5PhaseDemodHead(nn.Module):
    """Wraps `WhitenedOrthoAlphaHead` with `CrossSectionalPhaseDemodulator` or Holonic Tower.

    Uses module-level `contextvars.ContextVar` (deepcopy/pickle safe) plus weak-keyed
    `torch.utils.checkpoint` frame snapshots (both `use_reentrant=False` and `True`) so live
    autograd tensors are NEVER pinned on `self` across normal returns, exceptions, or backward
    recomputations.
    """

    def __init__(
        self,
        whitened_head: WhitenedOrthoAlphaHead,
        phase_demod: CrossSectionalPhaseDemodulator | None,
        holonic_tower: MultiScaleHolonicPhaseTower | None = None,
        tabm_mini_head: _F5TabMMiniHead | None = None,
    ) -> None:
        super().__init__()
        self.phase_demod = phase_demod
        self.holonic_tower = holonic_tower
        self.whitened_head = whitened_head
        self.tabm_mini_head = tabm_mini_head
        self._last_coherence: list[Tensor] = []
        self._holonic_diags: list[dict[str, Tensor]] = []
        self._step_mod_mask: list[Tensor | None] = []

    @contextlib.contextmanager
    def step_scope(self, mod_mask: Tensor | None, *, update_buffers: bool = True):
        scope: dict[str, Any] = {
            "mod_mask": mod_mask,
            "last_coherence": [],
            "holonic_diags": [],
            "update_buffers": bool(update_buffers),
            "_ckpt_refs": [],
            "_enter_ckpt_ref": _weak_ckpt_tok_ref(),
        }
        prev = _F5_HEAD_SCOPES.get()
        nxt = {} if prev is None else dict(prev)
        oid = id(self)
        nxt[oid] = scope
        token = _F5_HEAD_SCOPES.set(nxt)
        try:
            yield scope
        except BaseException:
            _clear_ckpt_refs(oid, scope["_ckpt_refs"])
            raise
        finally:
            _F5_HEAD_SCOPES.reset(token)
            scope["mod_mask"] = None
            scope["_ckpt_refs"].clear()

    def set_step_modality_mask(self, mod_mask: Tensor | None) -> None:
        self._step_mod_mask.clear()
        self._step_mod_mask.append(mod_mask)
        self._holonic_diags.clear()

    def pop_coherence(self) -> Tensor | None:
        if not self._last_coherence:
            return None
        val = self._last_coherence[-1]
        self._last_coherence.clear()
        return val

    def pop_holonic_diags(self) -> list[dict[str, Tensor]]:
        out = list(self._holonic_diags)
        self._holonic_diags.clear()
        self._step_mod_mask.clear()
        return out

    def forward(
        self,
        h: Tensor,
        exposures: Tensor | None = None,
        *,
        fm8_partition_ids: Tensor | None = None,
        single_part_legacy_parity: bool = False,
    ) -> dict[str, Tensor]:
        oid = id(self)
        smap = _F5_HEAD_SCOPES.get()
        scope = smap.get(oid) if smap is not None else None
        ckpt_hit = _find_active_checkpoint_token()
        is_recomp = False
        pre_holo_bufs: tuple[Tensor, ...] | None = None
        if ckpt_hit is not None and ckpt_hit[1]:
            found_ckpt, ckpt_payload = _lookup_ckpt_payload(
                oid, tok=ckpt_hit[0], recomp_fid=ckpt_hit[2]
            )
            if found_ckpt and ckpt_payload is not None:
                is_recomp = True
                saved_mm, pre_holo_bufs = ckpt_payload
                enter_ref = scope.get("_enter_ckpt_ref") if scope is not None else None
                same_ckpt_scope = (
                    scope is not None and enter_ref is not None and enter_ref() is ckpt_hit[0]
                )
                mm_val = scope["mod_mask"] if (same_ckpt_scope and scope is not None) else saved_mm
            elif scope is not None:
                mm_val = scope["mod_mask"]
            else:
                mm_val = self._step_mod_mask[-1] if self._step_mod_mask else None
        elif scope is not None:
            mm_val = scope["mod_mask"]
            if ckpt_hit is not None:
                _snap = (
                    tuple(b.detach().clone() for _, b in self.holonic_tower.named_buffers())
                    if self.holonic_tower is not None
                    else None
                )
                _record_ckpt_payload(oid, (mm_val, _snap), scope, tok=ckpt_hit[0])
        else:
            found_ckpt, ckpt_payload = (
                _lookup_ckpt_payload(oid, tok=ckpt_hit[0], recomp_fid=ckpt_hit[2])
                if ckpt_hit is not None
                else (False, None)
            )
            if found_ckpt and ckpt_payload is not None:
                is_recomp = True
                mm_val, pre_holo_bufs = ckpt_payload
            else:
                mm_val = self._step_mod_mask[-1] if self._step_mod_mask else None
        if self.holonic_tower is not None and int(h.shape[0]) > 0:
            if is_recomp:
                if pre_holo_bufs is not None:
                    _post_bufs = [
                        (b, b.detach().clone()) for _, b in self.holonic_tower.named_buffers()
                    ]
                    with torch.no_grad():
                        for (_b, _), _pre in zip(_post_bufs, pre_holo_bufs, strict=True):
                            _b.copy_(_pre)
                    try:
                        h_eff, h_diag = self.holonic_tower(
                            h, modality_mask=mm_val, update_persistence=False
                        )
                    finally:
                        with torch.no_grad():
                            for _b, _post in _post_bufs:
                                _b.copy_(_post)
                else:
                    h_eff, h_diag = self.holonic_tower(
                        h, modality_mask=mm_val, update_persistence=False
                    )
            else:
                scope_upd = True if scope is None else bool(scope.get("update_buffers", True))
                h_eff, h_diag = self.holonic_tower(
                    h, modality_mask=mm_val, update_persistence=bool(scope_upd)
                )
            if scope is not None and not is_recomp:
                scope["holonic_diags"].append(h_diag)
                scope["last_coherence"] = [h_diag["r_scale3_universe"]]
            elif not is_recomp and self._step_mod_mask:
                self._holonic_diags.append(h_diag)
                self._last_coherence.clear()
                self._last_coherence.append(h_diag["r_scale3_universe"])
        elif self.phase_demod is not None and int(h.shape[0]) > 0:
            if fm8_partition_ids is not None:
                h_eff, diag = _phase_demod_fm8_zero_sync(
                    self.phase_demod,
                    h,
                    fm8_partition_ids,
                    single_part_legacy_parity=single_part_legacy_parity,
                )
            else:
                h_eff, diag = self.phase_demod(h)
            if scope is not None and not is_recomp:
                scope["last_coherence"] = [diag["phase_coherence_mean"]]
            elif not is_recomp and self._step_mod_mask:
                self._last_coherence.clear()
                self._last_coherence.append(diag["phase_coherence_mean"])
        else:
            h_eff = h
        if fm8_partition_ids is not None:
            out = self.whitened_head(
                h_eff,
                exposures=exposures,
                fm8_partition_ids=fm8_partition_ids,
                single_part_legacy_parity=single_part_legacy_parity,
            )
        else:
            out = self.whitened_head(h_eff, exposures=exposures)
        if self.tabm_mini_head is not None:
            legacy_alpha = out["alpha"]
            alpha_tm, members_tm, std_tm = self.tabm_mini_head(
                h_eff,
                fm8_partition_ids=fm8_partition_ids,
                single_part_legacy_parity=single_part_legacy_parity,
            )
            # Zero-valued DDP autograd anchor prevents unused-parameter hang on whitened_head
            # under DDP(find_unused_parameters=False) while keeping 0-ULP output & 0*NaN safety!
            legacy_safe = torch.where(
                torch.isfinite(legacy_alpha), legacy_alpha, torch.zeros_like(legacy_alpha)
            )
            ddp_anchor = 0.0 * legacy_safe.sum()
            alpha_tm = alpha_tm + ddp_anchor
            members_tm = members_tm + ddp_anchor
            out = dict(out)
            out["alpha"] = alpha_tm
            out["alpha_members"] = members_tm
            out["tabm_mini_members"] = members_tm
            out["tabm_epistemic_std"] = std_tm
            out["pred_return"] = out["factor_return"] + alpha_tm
        return out


# ---------------------------------------------------------------------------
# Pillar 3: Agentic Tool-Using Core (Wave-6B T1..T6 + GRPO-LOTO + Precision Consensus)
# ---------------------------------------------------------------------------


class AgenticToolConsensusBlock(nn.Module):
    """Orchestrates Quant Tools + Wave-6B MarketAnalysisToolSuite (`T1..T6`) via GRPO-LOTO.

    Fuses 6 heterogeneous specialist tool views strictly through Bayesian
    `PrecisionWeightedToolConsensus` AFTER backbone `DCA+mHC` loops finish -> ZERO
    double-routing collapse, ZERO host-syncs, strictly `O(N)` to `N=6,000+`.
    """

    NUM_SPECIALISTS: int = 6

    def __init__(
        self,
        hidden_dim: int,
        *,
        context_dim: int = 12,
        n_horizons: int = 6,
        market: Literal["US", "CN", "CRYPTO"] = "US",
        aum_usd: float = 50_000_000.0,
    ) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.context_dim = int(context_dim)
        self.n_horizons = int(n_horizons)
        self.market = market

        self.market_tools = MarketAnalysisToolSuite(
            market=market,
            regime_dim=max(6, min(self.context_dim, 12)),
            aum_usd=aum_usd,
        )

        # 6 specialist projections mapping (h_core, specific T1..T6 features) -> R^D
        # Tool Global splits: T1(4), T2(4), T3(6), T4(4), T5(4), T6(8)
        # Tool Asset splits:  T1(2), T2(2), T3(1), T4(2), T5(2), T6(1)
        d = self.hidden_dim
        self.spec_projs = nn.ModuleList(
            [
                nn.Linear(d, d),  # S0: Core quant-tool hidden anchor
                nn.Linear(d + 4 + 2, d),  # S1: T1 RMT absorption & factor leverage
                nn.Linear(d + 4 + 2, d),  # S2: T2 Liquidity & Almgren-Chriss shortfall
                nn.Linear(d + 6 + 1, d),  # S3: T3 Kritzman-Li turbulence & vol tertile
                nn.Linear(d + 4 + 2, d),  # S4: T4 5-Modality divergence & freshness
                nn.Linear(d + 12 + 3, d),  # S5: T5 Conformal margin + T6 Counterfactual stress
            ]
        )
        for proj in self.spec_projs:
            nn.init.normal_(proj.weight, std=0.05 / math.sqrt(float(proj.in_features)))
            nn.init.zeros_(proj.bias)

        self.spec_norm = nn.LayerNorm(d)
        # GRPO-LOTO router over the 6 specialist branches (width-scaled std for O(1) logits!)
        self.loto_router = nn.Linear(d + self.context_dim, self.NUM_SPECIALISTS)
        nn.init.normal_(
            self.loto_router.weight, std=0.02 / math.sqrt(float(self.loto_router.in_features))
        )
        nn.init.zeros_(self.loto_router.bias)
        self.register_buffer(
            "grpo_loto_prior_bias", torch.zeros(self.NUM_SPECIALISTS, dtype=torch.float32)
        )
        self.register_buffer("grpo_loto_updates", torch.zeros(1, dtype=torch.float32))

        # Bayesian precision-weighted consensus across the 6 specialists
        self.precision_consensus = PrecisionWeightedToolConsensus(
            hidden_dim=d,
            context_dim=self.context_dim,
        )
        # Lightweight per-specialist scalar probe (enables zero-sync LOTO credit assignment!)
        self.spec_alpha_probe = nn.Linear(d, 1)
        nn.init.normal_(self.spec_alpha_probe.weight, std=0.02 / math.sqrt(float(d)))
        nn.init.zeros_(self.spec_alpha_probe.bias)

        # Residual alpha refinement head from consensus embedding
        self.agentic_alpha_head = nn.Linear(d, self.n_horizons)
        nn.init.normal_(self.agentic_alpha_head.weight, std=0.02 / math.sqrt(float(d)))
        nn.init.zeros_(self.agentic_alpha_head.bias)
        self.agentic_alpha_scale = nn.Parameter(torch.full((1,), 0.15, dtype=torch.float32))

    @torch.no_grad()
    def update_grpo_loto_prior(
        self,
        last_spec_alphas: Tensor,
        matured_targets_1d: Tensor,
        *,
        ema_decay: float = 0.85,
        step_size: float = 0.15,
        adv_std_floor: float = 0.005,
        matured_at_ts_ns: int | None = None,
        decision_ts_ns: int | None = None,
        is_oof: bool | None = None,
        require_matured: bool = False,
    ) -> Tensor:
        """Online train-only Dr. GRPO Leave-One-Tool-Out credit assignment (`0` syncs).

        Enforces `[ROI #2]` variance floor `adv_std.clamp_min(adv_std_floor)` (default `0.005`)
        and strict atomic matured `< t` OOF causality validation before any state check.
        """
        from mars_titan.v15.tier_b.intra_family_deep_coupling import (
            validate_v15_dr_grpo_oof_and_maturity,
        )

        validate_v15_dr_grpo_oof_and_maturity(
            is_oof=True if is_oof is None else is_oof,  # type: ignore[arg-type]
            matured_at_ts_ns=matured_at_ts_ns,
            decision_ts_ns=decision_ts_ns,
            require_matured=bool(require_matured),
            adv_std_floor=adv_std_floor,
            ema_decay=ema_decay,
            step_size=step_size,
        )
        if not self.training:
            return self.grpo_loto_prior_bias
        n_assets = int(last_spec_alphas.shape[0])
        if n_assets < 2 or int(matured_targets_1d.shape[0]) != n_assets:
            return self.grpo_loto_prior_bias

        dev = self.grpo_loto_prior_bias.device
        sa = _sanitize(last_spec_alphas.detach().to(device=dev, dtype=torch.float32))  # [N, 6]
        y = _sanitize(matured_targets_1d.detach().to(device=dev, dtype=torch.float32))  # [N]
        y_c = y - y.mean()
        y_norm = y_c.norm().clamp_min(1e-6)

        # Full ensemble correlation
        full_a = sa.mean(dim=-1)
        fa_c = full_a - full_a.mean()
        ic_full = (fa_c * y_c).sum() / (fa_c.norm().clamp_min(1e-6) * y_norm)

        # Leave-One-Tool-Out correlation across all 6 specialists in one vectorized op!
        m = self.NUM_SPECIALISTS
        sum_all = sa.sum(dim=-1, keepdim=True)  # [N, 1]
        loto_a = (sum_all - sa) / float(max(m - 1, 1))  # [N, 6]
        loto_c = loto_a - loto_a.mean(dim=0, keepdim=True)
        ic_loto = (loto_c * y_c.unsqueeze(-1)).sum(dim=0) / (
            loto_c.norm(dim=0).clamp_min(1e-6) * y_norm
        )  # [6]

        # Marginal value of tool j: A_j = IC(all) - IC(without j); Dr. GRPO floored std!
        raw_adv = ic_full - ic_loto
        adv_mean = raw_adv.mean()
        adv_std = (
            ((raw_adv - adv_mean).square().mean() + 1e-12)
            .sqrt()
            .clamp_min(max(float(adv_std_floor), 1e-6))
        )
        grpo_adv = ((raw_adv - adv_mean) / adv_std).clamp(-3.0, 3.0)

        prev_bias = torch.where(
            torch.isfinite(self.grpo_loto_prior_bias),
            self.grpo_loto_prior_bias,
            torch.zeros_like(self.grpo_loto_prior_bias),
        )
        new_bias = (float(ema_decay) * prev_bias + float(step_size) * grpo_adv).clamp(-2.0, 2.0)
        upd_ok = torch.isfinite(new_bias).all()
        self.grpo_loto_prior_bias.copy_(torch.where(upd_ok, new_bias, prev_bias))
        self.grpo_loto_updates.copy_(
            torch.where(upd_ok, self.grpo_loto_updates + 1.0, self.grpo_loto_updates)
        )
        return self.grpo_loto_prior_bias

    def forward(
        self,
        *,
        h_core: Tensor,
        loop_alphas: Tensor,
        vol_pred: Tensor,
        epist_err: Tensor,
        ctx: Tensor,
        w_prev: Tensor | None,
        adv_usd: Tensor | None,
        mod_mask: Tensor | None,
        mod_age: Tensor | None,
        update_tool_buffers: bool | None = None,
        fm8_partition_ids: Tensor | None = None,
        active_mask: Tensor | None = None,
    ) -> dict[str, Any]:
        """Run Wave-6B T1..T6 tools -> 6 Specialists -> GRPO-LOTO -> Precision Consensus."""
        n_assets = int(h_core.shape[0])
        dev, orig_dt = h_core.device, h_core.dtype
        do_update = (
            bool(self.training) if update_tool_buffers is None else bool(update_tool_buffers)
        )
        if n_assets == 0:
            z0 = torch.zeros((), device=dev, dtype=orig_dt)
            return dict(
                h_agentic=h_core,
                delta_alpha=torch.zeros((0, self.n_horizons), device=dev, dtype=orig_dt),
                spec_alphas=torch.zeros((0, self.NUM_SPECIALISTS), device=dev, dtype=orig_dt),
                epistemic_logvar_delta=torch.zeros(0, device=dev, dtype=orig_dt),
                tool_epistemic_var=torch.zeros(0, device=dev, dtype=orig_dt),
                router_weights=torch.zeros((0, self.NUM_SPECIALISTS), device=dev, dtype=orig_dt),
                tool_global_vec=torch.zeros((1, 30), device=dev, dtype=orig_dt),
                mean_epistemic_var=z0,
            )

        # Build strictly causal inputs for MarketAnalysisToolSuite (0 lookahead, 0 syncs!)
        la = _sanitize(loop_alphas.float())  # [N, K_signals]
        if la.ndim == 1:
            la = la.unsqueeze(-1)
        v_1d = vol_pred[:, 0] if vol_pred.ndim >= 2 else vol_pred.reshape(n_assets)
        e_1d = epist_err[:, 0] if epist_err.ndim >= 2 else epist_err.reshape(n_assets)
        vol_1d = _sanitize(v_1d.float(), fill=0.02).clamp(1e-4, 1.0)
        unc_1d = (_sanitize(e_1d.float(), fill=0.02) * 10.0).clamp(0.0, 10.0)
        wp_1d = (
            _sanitize(w_prev.float()).reshape(n_assets)
            if (w_prev is not None and int(w_prev.numel()) == n_assets)
            else torch.zeros((n_assets,), device=dev, dtype=torch.float32)
        )
        adv_1d = (
            _sanitize(adv_usd.float(), fill=1e7).clamp_min(1e4).reshape(n_assets)
            if (adv_usd is not None and int(adv_usd.numel()) == n_assets)
            else torch.full((n_assets,), 1e7, device=dev, dtype=torch.float32)
        )
        ctx_f = _sanitize(ctx.float(), clip=8.0)
        r_dim = self.market_tools.t3_turbulence.regime_dim
        if int(ctx_f.shape[-1]) >= r_dim:
            ctx_reg = ctx_f[:, :r_dim]
        else:
            pad_r = torch.zeros(
                (n_assets, r_dim - int(ctx_f.shape[-1])), device=dev, dtype=torch.float32
            )
            ctx_reg = torch.cat((ctx_f, pad_r), dim=-1)

        if mod_mask is not None and mod_mask.shape == (n_assets, 5):
            if mod_mask.dtype in (torch.int8, torch.int16, torch.int32, torch.int64):
                mm_i = mod_mask.to(device=dev)
                mm_2d = ((mm_i >= 0) & (mm_i <= 1)).to(dtype=torch.float32)
            else:
                mm_2d = _sanitize(mod_mask.float()).clamp(0.0, 1.0)
        else:
            mm_2d = torch.ones((n_assets, 5), device=dev, dtype=torch.float32)
        ma_2d = (
            _sanitize(mod_age.float()).clamp(0.0, 600.0)
            if (mod_age is not None and mod_age.shape == (n_assets, 5))
            else torch.zeros((n_assets, 5), device=dev, dtype=torch.float32)
        )
        # 5-modality signal slices from h_core splits (exact 5 non-empty splits for any D >= 5!)
        mod_chunks = torch.tensor_split(h_core.float(), 5, dim=-1)
        mod_s_2d = torch.stack([ch.mean(dim=-1) for ch in mod_chunks], dim=-1)
        a_draft = la.mean(dim=-1)

        w_dt = self.spec_projs[0].weight.dtype
        valid_p: Tensor | None = None

        if fm8_partition_ids is not None:
            from .granular_heads import _prepare_fm8_buckets

            _, valid_p, p_safe = _prepare_fm8_buckets(fm8_partition_ids, n_assets, dev)
            codes_9, lut_128 = _get_fm8_legal_tables(dev)
            b_idx = lut_128[p_safe]  # [N] in 0..8
            mask_bn = (p_safe.unsqueeze(0) == codes_9.unsqueeze(1)) & valid_p.unsqueeze(0)  # [9, N]
            mask_bn_f = mask_bn.to(dtype=torch.float32)
            cnt_b = mask_bn_f.sum(dim=1, keepdim=True).clamp_min(1.0)  # [9, 1]

            # Per-bucket zero-sync masked inputs (0.000e+00 bleed across buckets & PAD!)
            a_b = a_draft.unsqueeze(0) * mask_bn_f
            a_mean_b = a_b.sum(dim=1, keepdim=True) / cnt_b
            a_c_b = (a_b - a_mean_b) * mask_bn_f
            w_cand_b = (a_c_b / a_c_b.abs().sum(dim=1, keepdim=True).clamp_min(1e-6)).clamp(
                -0.08, 0.08
            )
            reg_vec_b = (ctx_reg.unsqueeze(0) * mask_bn_f.unsqueeze(-1)).sum(dim=1) / cnt_b
            fam_scores_b = la.unsqueeze(0) * mask_bn_f.unsqueeze(-1)
            wp_b = wp_1d.unsqueeze(0) * mask_bn_f
            vol_b = torch.where(mask_bn, vol_1d.unsqueeze(0), vol_1d.new_full((), 0.02))
            adv_b = torch.where(mask_bn, adv_1d.unsqueeze(0), adv_1d.new_full((), 1e7))
            unc_b = unc_1d.unsqueeze(0) * mask_bn_f
            mod_s_b = mod_s_2d.unsqueeze(0) * mask_bn_f.unsqueeze(-1)
            mm_b = mm_2d.unsqueeze(0) * mask_bn_f.unsqueeze(-1)
            ma_b = ma_2d.unsqueeze(0) * mask_bn_f.unsqueeze(-1)

            t_out_b = self.market_tools(
                family_scores=fam_scores_b,
                w_cand=w_cand_b,
                w_prev=wp_b,
                vol=vol_b,
                adv_usd=adv_b,
                asset_mask=mask_bn_f,
                asset_uncertainty=unc_b,
                regime_features=reg_vec_b,
                mod_scores=mod_s_b,
                mod_mask=mm_b,
                mod_age=ma_b,
            )
            if do_update:
                v_f_all = valid_p.to(dtype=torch.float32)
                reg_all = (ctx_reg * v_f_all.unsqueeze(-1)).sum(dim=0, keepdim=True) / (
                    v_f_all.sum().clamp_min(1.0)
                )
                act_frac_all = (
                    (t_out_b["t4"]["active_mod_frac"] * mask_bn_f.sum(dim=1)).sum()
                    / v_f_all.sum().clamp_min(1.0)
                ).reshape(1)
                self.market_tools.update_causal_buffers(
                    regime_features=reg_all,
                    vol=vol_1d.unsqueeze(0),
                    asset_mask=v_f_all.unsqueeze(0),
                    active_mod_frac=act_frac_all,
                )

            ar_n = torch.arange(n_assets, device=dev, dtype=torch.int64)
            g1 = t_out_b["t1"]["global_vec"].to(dtype=w_dt)[b_idx]
            a1 = t_out_b["t1"]["asset_vec"].to(dtype=w_dt)[b_idx, ar_n]
            g2 = t_out_b["t2"]["global_vec"].to(dtype=w_dt)[b_idx]
            a2 = t_out_b["t2"]["asset_vec"].to(dtype=w_dt)[b_idx, ar_n]
            g3 = t_out_b["t3"]["global_vec"].to(dtype=w_dt)[b_idx]
            a3 = t_out_b["t3"]["asset_vec"].to(dtype=w_dt)[b_idx, ar_n]
            g4 = t_out_b["t4"]["global_vec"].to(dtype=w_dt)[b_idx]
            a4 = t_out_b["t4"]["asset_vec"].to(dtype=w_dt)[b_idx, ar_n]
            g56 = torch.cat((t_out_b["t5"]["global_vec"], t_out_b["t6"]["global_vec"]), dim=-1).to(
                dtype=w_dt
            )[b_idx]
            a56 = torch.cat(
                (
                    t_out_b["t5"]["asset_vec"][b_idx, ar_n],
                    t_out_b["t6"]["asset_vec"][b_idx, ar_n],
                ),
                dim=-1,
            ).to(dtype=w_dt)
            rel_n = torch.where(
                valid_p,
                t_out_b["t4"]["asset_mod_reliability"][b_idx, ar_n],
                torch.zeros(
                    (n_assets,), device=dev, dtype=t_out_b["t4"]["asset_mod_reliability"].dtype
                ),
            )
            t_out: dict[str, Any] = dict(
                tool_global_vec=t_out_b["tool_global_vec"].mean(dim=0, keepdim=True),
                t4=dict(asset_mod_reliability=rel_n.unsqueeze(0)),
            )
            hc_raw = _sanitize(h_core.to(dtype=w_dt))
            hc = torch.where(valid_p.unsqueeze(-1), hc_raw, torch.zeros_like(hc_raw))
            ctx_f = torch.where(valid_p.unsqueeze(-1), ctx_f, torch.zeros_like(ctx_f))
        elif active_mask is not None:
            am_b = active_mask.to(device=dev, dtype=torch.bool).reshape(n_assets)
            am_f = am_b.to(dtype=torch.float32)
            all_act = am_b.all()
            cnt_a = am_f.sum().clamp_min(1.0)
            valid_p = am_b

            a_m = a_draft * am_f
            a_mean_m = torch.where(all_act, a_draft.mean(), a_m.sum() / cnt_a)
            a_c = (a_draft - a_mean_m) * am_f
            w_cand = (a_c / a_c.abs().sum().clamp_min(1e-6)).clamp(-0.08, 0.08).unsqueeze(0)
            reg_m = (ctx_reg * am_f.unsqueeze(-1)).sum(dim=0, keepdim=True) / cnt_a
            reg_vec = torch.where(all_act, ctx_reg.mean(dim=0, keepdim=True), reg_m)
            fam_scores = (la * am_f.unsqueeze(-1)).unsqueeze(0)
            wp = (wp_1d * am_f).unsqueeze(0)
            vol = torch.where(am_b, vol_1d, vol_1d.new_full((), 0.02)).unsqueeze(0)
            adv = torch.where(am_b, adv_1d, adv_1d.new_full((), 1e7)).unsqueeze(0)
            unc = (unc_1d * am_f).unsqueeze(0)
            mod_s = (mod_s_2d * am_f.unsqueeze(-1)).unsqueeze(0)
            mm = (mm_2d * am_f.unsqueeze(-1)).unsqueeze(0)
            ma = (ma_2d * am_f.unsqueeze(-1)).unsqueeze(0)
            mask = am_f.unsqueeze(0)

            t_out = self.market_tools(
                family_scores=fam_scores,
                w_cand=w_cand,
                w_prev=wp,
                vol=vol,
                adv_usd=adv,
                asset_mask=mask,
                asset_uncertainty=unc,
                regime_features=reg_vec,
                mod_scores=mod_s,
                mod_mask=mm,
                mod_age=ma,
            )
            if do_update:
                self.market_tools.update_causal_buffers(
                    regime_features=reg_vec,
                    vol=vol,
                    asset_mask=mask,
                    active_mod_frac=t_out["t4"]["active_mod_frac"],
                )
            hc_raw = _sanitize(h_core.to(dtype=w_dt))
            hc = torch.where(am_b.unsqueeze(-1), hc_raw, torch.zeros_like(hc_raw))
            ctx_f = torch.where(am_b.unsqueeze(-1), ctx_f, torch.zeros_like(ctx_f))
            g1 = t_out["t1"]["global_vec"].to(dtype=w_dt).expand(n_assets, -1)
            a1 = t_out["t1"]["asset_vec"].squeeze(0).to(dtype=w_dt)
            g2 = t_out["t2"]["global_vec"].to(dtype=w_dt).expand(n_assets, -1)
            a2 = t_out["t2"]["asset_vec"].squeeze(0).to(dtype=w_dt)
            g3 = t_out["t3"]["global_vec"].to(dtype=w_dt).expand(n_assets, -1)
            a3 = t_out["t3"]["asset_vec"].squeeze(0).to(dtype=w_dt)
            g4 = t_out["t4"]["global_vec"].to(dtype=w_dt).expand(n_assets, -1)
            a4 = t_out["t4"]["asset_vec"].squeeze(0).to(dtype=w_dt)
            g56 = (
                torch.cat((t_out["t5"]["global_vec"], t_out["t6"]["global_vec"]), dim=-1)
                .to(dtype=w_dt)
                .expand(n_assets, -1)
            )
            a56 = torch.cat(
                (t_out["t5"]["asset_vec"].squeeze(0), t_out["t6"]["asset_vec"].squeeze(0)),
                dim=-1,
            ).to(dtype=w_dt)
        else:
            fam_scores = la.unsqueeze(0)  # [1, N, K]
            vol = vol_1d.unsqueeze(0)
            mask = torch.ones((1, n_assets), device=dev, dtype=torch.float32)
            unc = unc_1d.unsqueeze(0)
            a_c = a_draft - a_draft.mean()
            w_cand = (a_c / a_c.abs().sum().clamp_min(1e-6)).clamp(-0.08, 0.08).unsqueeze(0)
            wp = wp_1d.unsqueeze(0)
            adv = adv_1d.unsqueeze(0)
            reg_vec = ctx_reg.mean(dim=0, keepdim=True)
            mm = mm_2d.unsqueeze(0)
            ma = ma_2d.unsqueeze(0)
            mod_s = mod_s_2d.unsqueeze(0)

            t_out = self.market_tools(
                family_scores=fam_scores,
                w_cand=w_cand,
                w_prev=wp,
                vol=vol,
                adv_usd=adv,
                asset_mask=mask,
                asset_uncertainty=unc,
                regime_features=reg_vec,
                mod_scores=mod_s,
                mod_mask=mm,
                mod_age=ma,
            )
            if do_update:
                self.market_tools.update_causal_buffers(
                    regime_features=reg_vec,
                    vol=vol,
                    asset_mask=mask,
                    active_mod_frac=t_out["t4"]["active_mod_frac"],
                )

            hc = _sanitize(h_core.to(dtype=w_dt))
            g1 = t_out["t1"]["global_vec"].to(dtype=w_dt).expand(n_assets, -1)
            a1 = t_out["t1"]["asset_vec"].squeeze(0).to(dtype=w_dt)
            g2 = t_out["t2"]["global_vec"].to(dtype=w_dt).expand(n_assets, -1)
            a2 = t_out["t2"]["asset_vec"].squeeze(0).to(dtype=w_dt)
            g3 = t_out["t3"]["global_vec"].to(dtype=w_dt).expand(n_assets, -1)
            a3 = t_out["t3"]["asset_vec"].squeeze(0).to(dtype=w_dt)
            g4 = t_out["t4"]["global_vec"].to(dtype=w_dt).expand(n_assets, -1)
            a4 = t_out["t4"]["asset_vec"].squeeze(0).to(dtype=w_dt)
            g56 = (
                torch.cat((t_out["t5"]["global_vec"], t_out["t6"]["global_vec"]), dim=-1)
                .to(dtype=w_dt)
                .expand(n_assets, -1)
            )
            a56 = torch.cat(
                (t_out["t5"]["asset_vec"].squeeze(0), t_out["t6"]["asset_vec"].squeeze(0)), dim=-1
            ).to(dtype=w_dt)

        s0 = self.spec_projs[0](hc)
        s1 = self.spec_projs[1](torch.cat((hc, g1, a1), dim=-1))
        s2 = self.spec_projs[2](torch.cat((hc, g2, a2), dim=-1))
        s3 = self.spec_projs[3](torch.cat((hc, g3, a3), dim=-1))
        s4 = self.spec_projs[4](torch.cat((hc, g4, a4), dim=-1))
        s5 = self.spec_projs[5](torch.cat((hc, g56, a56), dim=-1))

        h_specs = self.spec_norm(F.silu(torch.stack((s0, s1, s2, s3, s4, s5), dim=1)))  # [N, 6, D]
        spec_alphas = self.spec_alpha_probe(h_specs).squeeze(-1)  # [N, 6]

        # GRPO-LOTO router weights
        if int(ctx_f.shape[-1]) >= self.context_dim:
            ctx_r = ctx_f[:, : self.context_dim].to(dtype=w_dt)
        else:
            pad_c = torch.zeros(
                (n_assets, self.context_dim - int(ctx_f.shape[-1])), device=dev, dtype=w_dt
            )
            ctx_r = torch.cat((ctx_f.to(dtype=w_dt), pad_c), dim=-1)
        prior_b = self.grpo_loto_prior_bias.to(device=dev, dtype=w_dt).unsqueeze(0)
        r_logits = self.loto_router(torch.cat((hc, ctx_r), dim=-1)) + prior_b
        r_weights = F.softmax(r_logits.clamp(-8.0, 8.0), dim=-1)

        # Bayesian Precision-Weighted Consensus across all 6 tool specialists
        h_cons, cons_diag = self.precision_consensus(
            h_specs, router_weights=r_weights, context=ctx_r
        )
        scale = torch.tanh(self.agentic_alpha_scale.to(device=dev, dtype=w_dt))
        # Include light residual contribution from spec_alphas so probe trains cleanly too!
        probe_blend = (spec_alphas * r_weights).sum(dim=-1, keepdim=True)
        delta_alpha = scale * (self.agentic_alpha_head(h_cons) + 0.05 * probe_blend)
        h_agentic = hc + 0.25 * h_cons
        ep_delta = cons_diag["epistemic_logvar_delta"]
        ep_var = cons_diag["tool_epistemic_var"]
        mean_ep_var = cons_diag["mean_epistemic_var"]
        if valid_p is not None:
            vcol = valid_p.unsqueeze(-1)
            h_agentic = torch.where(vcol, h_agentic, torch.zeros_like(h_agentic))
            delta_alpha = torch.where(vcol, delta_alpha, torch.zeros_like(delta_alpha))
            spec_alphas = torch.where(vcol, spec_alphas, torch.zeros_like(spec_alphas))
            r_weights = torch.where(vcol, r_weights, torch.zeros_like(r_weights))
            ep_delta = torch.where(valid_p, ep_delta, torch.zeros_like(ep_delta))
            ep_var = torch.where(valid_p, ep_var, torch.zeros_like(ep_var))
            mean_ep_var = ep_var.sum() / valid_p.to(dtype=ep_var.dtype).sum().clamp_min(1.0)

        return dict(
            h_agentic=h_agentic.to(dtype=orig_dt),
            delta_alpha=delta_alpha.to(dtype=orig_dt),
            spec_alphas=spec_alphas.to(dtype=orig_dt),
            epistemic_logvar_delta=ep_delta.to(dtype=orig_dt),
            tool_epistemic_var=ep_var.to(dtype=orig_dt),
            router_weights=r_weights.to(dtype=orig_dt),
            tool_global_vec=t_out["tool_global_vec"].to(dtype=orig_dt),
            mean_epistemic_var=mean_ep_var.to(dtype=orig_dt),
            t_out=t_out,
        )


# ---------------------------------------------------------------------------
# Pillar 4: Genuine Causal Test-Time Computing (`Best-of-S`, S=5, 0 Lookahead)
# ---------------------------------------------------------------------------


class CausalBestOfSTTCVerifier(nn.Module):
    """Causal Test-Time Computing (`Best-of-S`, `S=5`) Counterfactual Re-Ranker (0 lookahead).

    Generates `S=5` structured domain-interpretable alpha candidates strictly from `<= t`
    observables, verifies ALL `S=5` in parallel via Wave-6B `PreTradeCounterfactualStressTool`
    (`T6`, 5 instantaneous shocks) + factor neutrality + turnover stability, re-ranks via
    learned soft-temperature weights, and enriches epistemic uncertainty with cross-candidate
    TTC disagreement!
    """

    NUM_CANDIDATES: int = 5

    def __init__(self, *, aum_usd: float = 50_000_000.0, stress_budget: float = 0.035) -> None:
        super().__init__()
        self.stress_tool = PreTradeCounterfactualStressTool(
            aum_usd=aum_usd, stress_budget=stress_budget
        )
        # Learnable candidate generation scales & verification re-ranking weights
        self.cand_scales = nn.Parameter(
            torch.full((self.NUM_CANDIDATES,), 0.5, dtype=torch.float32)
        )
        self.ttc_temp_raw = nn.Parameter(torch.full((1,), 1.5, dtype=torch.float32))
        self.score_weights = nn.Parameter(torch.full((4,), 0.5, dtype=torch.float32))
        self.ttc_epist_scale = nn.Parameter(torch.full((1,), 0.25, dtype=torch.float32))

    @staticmethod
    def _weights_from_alpha(alpha_1d: Tensor) -> Tensor:
        """Map `[S, N]` alpha candidates to dollar-neutral L1=1 candidate weights (0 syncs)."""
        a_c = alpha_1d - alpha_1d.mean(dim=-1, keepdim=True)
        l1 = a_c.abs().sum(dim=-1, keepdim=True).clamp_min(1e-6)
        return (a_c / l1).clamp(-0.10, 0.10)

    def forward(
        self,
        *,
        alpha_base: Tensor,
        vol_pred: Tensor,
        epist_err: Tensor,
        exposures: Tensor | None,
        w_prev: Tensor | None,
        adv_usd: Tensor | None,
        tool_reliability: Tensor | None = None,
        valid_mask: Tensor | None = None,
    ) -> dict[str, Tensor]:
        """Generate & verify `S=5` causal candidates, emitting re-ranked alpha & TTC telemetry."""
        n_assets = int(alpha_base.shape[0])
        orig_dt = alpha_base.dtype
        dev = alpha_base.device
        calc_dt = _calc_dtype(orig_dt)
        if n_assets == 0:
            return dict(
                alpha_ttc=alpha_base,
                ttc_candidate_weights=torch.full(
                    (self.NUM_CANDIDATES,),
                    1.0 / float(self.NUM_CANDIDATES),
                    device=dev,
                    dtype=orig_dt,
                ),
                ttc_candidate_scores=torch.zeros(self.NUM_CANDIDATES, device=dev, dtype=orig_dt),
                ttc_best_idx=torch.zeros((), device=dev, dtype=torch.long),
                ttc_stress_improvement=torch.zeros((), device=dev, dtype=orig_dt),
                ttc_epistemic_var=torch.zeros(0, device=dev, dtype=orig_dt),
                ttc_epistemic_delta=torch.zeros(0, device=dev, dtype=orig_dt),
            )

        with _autocast_disabled(dev):
            vm_b: Tensor | None = (
                valid_mask.to(device=dev, dtype=torch.bool).reshape(n_assets)
                if valid_mask is not None
                else None
            )
            vm_f = (
                vm_b.to(dtype=calc_dt)
                if vm_b is not None
                else torch.ones((n_assets,), device=dev, dtype=calc_dt)
            )
            cnt_v = vm_f.sum().clamp_min(1.0)

            a0 = _sanitize(alpha_base.to(dtype=calc_dt))  # [N, H]
            is_1d = a0.ndim == 1
            if is_1d:
                a0 = a0.unsqueeze(-1)
            if vm_b is not None:
                a0 = torch.where(vm_b.unsqueeze(-1), a0, torch.zeros_like(a0))
            v = _sanitize(vol_pred.to(dtype=calc_dt), fill=0.02).clamp(1e-4, 1.0)
            v1 = v[:, 0] if v.ndim == 2 else v
            ep = _sanitize(epist_err.to(dtype=calc_dt), fill=0.02).clamp(1e-4, 2.0)
            ep1 = ep[:, 0] if ep.ndim == 2 else ep
            cs = F.softplus(self.cand_scales.to(device=dev, dtype=calc_dt))

            # Candidate 0: Baseline EpistemicLoopSimplex anchor
            c0 = a0 * (1.0 + 0.05 * torch.tanh(cs[0] - 0.5))

            # Candidate 1: Uncertainty- & volatility-damped defensive candidate
            ep_mean = (ep1 * vm_f).sum() / cnt_v
            v_mean = (v1 * vm_f).sum() / cnt_v
            damp = 1.0 / (
                1.0 + cs[1] * (ep1 / ep_mean.clamp_min(1e-4) + v1 / v_mean.clamp_min(1e-4))
            )
            c1 = a0 * damp.unsqueeze(-1)

            # Candidate 2: Strictly causal cross-sectional factor-neutralized residual candidate
            if (
                exposures is not None
                and int(exposures.shape[0]) == n_assets
                and int(exposures.shape[-1]) > 0
            ):
                f_mat = _sanitize(exposures.to(device=dev, dtype=calc_dt), clip=10.0)  # [N, F]
                if vm_b is not None:
                    f_mat = torch.where(vm_b.unsqueeze(-1), f_mat, torch.zeros_like(f_mat))
                f_dim = int(f_mat.shape[-1])
                gram = (f_mat.T @ f_mat) / cnt_v
                eye_f = torch.eye(f_dim, device=dev, dtype=calc_dt)
                rhs = (f_mat.T @ a0) / cnt_v
                beta_f, _ = torch.linalg.solve_ex(gram + 0.1 * eye_f, rhs, check_errors=False)
                a_neut = a0 - f_mat @ beta_f
                mix_n = torch.sigmoid(cs[2])
                c2 = (1.0 - mix_n) * a0 + mix_n * a_neut
            else:
                a_med = a0 - (a0.sum(dim=0, keepdim=True) / cnt_v)
                c2 = a0 * (1.0 - 0.15 * torch.sigmoid(cs[2])) + 0.15 * torch.sigmoid(cs[2]) * a_med

            # Candidate 3: Low-turnover / previous-holdings inertia candidate
            wp = (
                _sanitize(w_prev.to(device=dev, dtype=calc_dt)).reshape(n_assets)
                if (w_prev is not None and int(w_prev.numel()) == n_assets)
                else torch.zeros(n_assets, device=dev, dtype=calc_dt)
            )
            if vm_b is not None:
                all_vm = vm_b.all()
                wp = torch.where(vm_b, wp, torch.zeros_like(wp))
                a0_abs_mean = torch.where(
                    all_vm, a0.abs().mean(), (a0.abs().mean(dim=-1) * vm_f).sum() / cnt_v
                )
                wp_abs_mean = torch.where(all_vm, wp.abs().mean(), (wp.abs() * vm_f).sum() / cnt_v)
            else:
                all_vm = None
                a0_abs_mean = a0.abs().mean()
                wp_abs_mean = wp.abs().mean()
            wp_scale = a0_abs_mean.clamp_min(1e-4) * (wp / wp_abs_mean.clamp_min(1e-4))
            mix_to = 0.35 * torch.sigmoid(cs[3])
            c3 = (1.0 - mix_to) * a0 + mix_to * wp_scale.unsqueeze(-1)

            # Candidate 4: High-conviction outlier-trimmed & reliability-weighted candidate
            if vm_b is not None and all_vm is not None:
                a_mean_c4 = torch.where(
                    all_vm,
                    a0.mean(dim=0, keepdim=True),
                    (a0 * vm_f.unsqueeze(-1)).sum(dim=0, keepdim=True) / cnt_v,
                )
                a_cen = (a0 - a_mean_c4) * vm_f.unsqueeze(-1)
            else:
                a_mean_c4 = a0.mean(dim=0, keepdim=True)
                a_cen = a0 - a_mean_c4
            a_smax = a_cen.detach().abs().amax(dim=0, keepdim=True).clamp_min(1.0)
            a_u = a_cen / a_smax
            a_eps_u = ((1e-8 / a_smax) / a_smax).clamp_min(1e-30)
            if vm_b is not None and all_vm is not None:
                a_var_u = torch.where(
                    all_vm,
                    a_u.square().mean(dim=0, keepdim=True),
                    a_u.square().sum(dim=0, keepdim=True) / cnt_v,
                )
            else:
                a_var_u = a_u.square().mean(dim=0, keepdim=True)
            a_std_u = (a_var_u + a_eps_u).sqrt()
            a_std = a_std_u * a_smax
            rel = (
                _sanitize(tool_reliability.to(device=dev, dtype=calc_dt), fill=1.0).reshape(
                    n_assets, 1
                )
                if (tool_reliability is not None and int(tool_reliability.numel()) == n_assets)
                else torch.ones((n_assets, 1), device=dev, dtype=calc_dt)
            )
            a0_arg = (a0 / a_smax) / (a_std_u * (0.8 + 0.5 * cs[4])).clamp_min(1e-6)
            c4 = a_std.clamp_max(1e6) * torch.tanh(a0_arg) * (0.5 + 0.5 * rel)

            cands = torch.stack((c0, c1, c2, c3, c4), dim=0)  # [S=5, N, H]
            if vm_b is not None:
                cands = torch.where(vm_b.view(1, n_assets, 1), cands, torch.zeros_like(cands))
            cands_h0 = cands[:, :, 0]  # [5, N]
            if vm_b is not None and all_vm is not None:
                a_m_s = torch.where(
                    all_vm,
                    cands_h0.mean(dim=-1, keepdim=True),
                    (cands_h0 * vm_f.unsqueeze(0)).sum(dim=-1, keepdim=True) / cnt_v,
                )
                a_c_s = (cands_h0 - a_m_s) * vm_f.unsqueeze(0)
                w_cands = (a_c_s / a_c_s.abs().sum(dim=-1, keepdim=True).clamp_min(1e-6)).clamp(
                    -0.10, 0.10
                )
            else:
                w_cands = self._weights_from_alpha(cands_h0)  # [5, N]

            # Vectorized pre-trade T6 counterfactual stress verification over ALL S=5 candidates!
            s_num = self.NUM_CANDIDATES
            wp_rep = wp.unsqueeze(0).expand(s_num, -1)
            v_rep = v1.unsqueeze(0).expand(s_num, -1)
            adv = (
                _sanitize(adv_usd.to(device=dev, dtype=calc_dt), fill=1e7)
                .clamp_min(1e4)
                .reshape(1, n_assets)
                .expand(s_num, -1)
                if (adv_usd is not None and int(adv_usd.numel()) == n_assets)
                else torch.full((s_num, n_assets), 1e7, device=dev, dtype=calc_dt)
            )
            m_rep = vm_f.unsqueeze(0).expand(s_num, -1)
            t6_res = self.stress_tool(w_cands, wp_rep, cands_h0, v_rep, adv, m_rep)

            sig_snr = (w_cands * (a0[:, 0].unsqueeze(0) / (ep1.unsqueeze(0) + 1e-3))).sum(dim=-1)
            stress_res = t6_res["worst_case_pnl"] * 25.0
            if (
                exposures is not None
                and int(exposures.shape[0]) == n_assets
                and int(exposures.shape[-1]) > 0
            ):
                f_mat = _sanitize(exposures.to(device=dev, dtype=calc_dt), clip=10.0)
                if vm_b is not None:
                    f_mat = torch.where(vm_b.unsqueeze(-1), f_mat, torch.zeros_like(f_mat))
                f_leak = ((w_cands @ f_mat).square().mean(dim=-1) + 1e-12).sqrt()
            else:
                f_leak = torch.zeros(s_num, device=dev, dtype=calc_dt)
            to_pen = ((w_cands - wp_rep).abs() * m_rep).sum(dim=-1)

            sw = F.softplus(self.score_weights.to(device=dev, dtype=calc_dt))
            cand_scores = (
                sw[0] * torch.tanh(sig_snr) + sw[1] * stress_res - sw[2] * f_leak - sw[3] * to_pen
            )
            s_mean = cand_scores.mean()
            s_std = ((cand_scores - s_mean).square().mean() + 1e-6).sqrt()
            norm_scores = (cand_scores - s_mean) / s_std
            temp = F.softplus(self.ttc_temp_raw.to(device=dev, dtype=calc_dt)) + 0.25
            ttc_w = F.softmax((temp * norm_scores).clamp(-8.0, 8.0), dim=0)  # [5]

            alpha_ttc = (ttc_w.view(s_num, 1, 1) * cands).sum(dim=0)  # [N, H]
            diff_c = cands - alpha_ttc.unsqueeze(0)
            diff_s = diff_c.detach().abs().amax(dim=(0, 2)).clamp_min(1.0)  # [N]
            diff_u = diff_c / diff_s.view(1, n_assets, 1)
            ttc_var_u = (ttc_w.view(s_num, 1, 1) * diff_u.square()).sum(dim=0)
            ttc_var_u_n = ttc_var_u.mean(dim=-1)
            ttc_var_n = ttc_var_u_n * (diff_s.clamp_max(1e15).square())
            ep_scale = F.softplus(self.ttc_epist_scale.to(device=dev, dtype=calc_dt))
            log_small = torch.log1p(
                (ttc_var_u_n * (diff_s.clamp_max(1e6).square()) / 1e-4).clamp_min(0.0)
            )
            log_large = 2.0 * torch.log(diff_s.clamp_min(1.0)) + torch.log(
                (ttc_var_u_n / 1e-4 + (1.0 / diff_s.clamp_min(1.0)).square()).clamp_min(1e-30)
            )
            ttc_ep_delta = ep_scale * torch.where(diff_s > 1e6, log_large, log_small)
            if vm_b is not None:
                alpha_ttc = torch.where(vm_b.unsqueeze(-1), alpha_ttc, torch.zeros_like(alpha_ttc))
                ttc_var_n = torch.where(vm_b, ttc_var_n, torch.zeros_like(ttc_var_n))
                ttc_ep_delta = torch.where(vm_b, ttc_ep_delta, torch.zeros_like(ttc_ep_delta))

            if vm_b is not None and all_vm is not None:
                a_f0 = alpha_ttc[:, 0].unsqueeze(0)
                a_fm = torch.where(
                    all_vm,
                    a_f0.mean(dim=-1, keepdim=True),
                    (a_f0 * vm_f.unsqueeze(0)).sum(dim=-1, keepdim=True) / cnt_v,
                )
                a_fc = (a_f0 - a_fm) * vm_f.unsqueeze(0)
                w_final = (a_fc / a_fc.abs().sum(dim=-1, keepdim=True).clamp_min(1e-6)).clamp(
                    -0.10, 0.10
                )
            else:
                w_final = self._weights_from_alpha(alpha_ttc[:, 0].unsqueeze(0))
            t6_fin = self.stress_tool(
                w_final,
                wp.unsqueeze(0),
                alpha_ttc[:, 0].unsqueeze(0),
                v1.unsqueeze(0),
                adv[:1],
                m_rep[:1],
            )
            stress_imp = t6_fin["worst_case_pnl"].squeeze(0) - t6_res["worst_case_pnl"][0]

            if is_1d:
                alpha_ttc = alpha_ttc.squeeze(-1)

        return dict(
            alpha_ttc=alpha_ttc.to(dtype=orig_dt),
            ttc_candidate_weights=ttc_w.to(dtype=orig_dt),
            ttc_candidate_scores=cand_scores.to(dtype=orig_dt),
            ttc_best_idx=torch.argmax(cand_scores),
            ttc_stress_improvement=stress_imp.to(dtype=orig_dt),
            ttc_epistemic_var=ttc_var_n.to(dtype=orig_dt),
            ttc_epistemic_delta=ttc_ep_delta.to(dtype=orig_dt),
        )


# ---------------------------------------------------------------------------
# Official 5th TFM Family: `MarsTitanF5ApexAgentic`
# ---------------------------------------------------------------------------


F5_VARIANTS: dict[str, dict[str, Any]] = {
    "F5_apex_agentic": dict(
        description=(
            "Official 5th TFM Family: Full 5-Pillar MARS-TITAN Apex Agentic "
            "(3MEM+StudentT + FHRR/SigmoidMoE/mHC/DCA/OrthoBasis/PhaseDemod + "
            "Quant+T1..T6 GRPO-LOTO/PrecisionConsensus + Causal Best-of-5 TTC + "
            "MM3 + WhitenedOrthoTabM K=16)."
        ),
        hidden_dim=128,
        max_loops=3,
        num_experts=8,
        expert_top_k=2,
        n_landmarks=16,
        n_heads=4,
        tabm_k=16,
        use_mm3_frontier=True,
        use_agentic_tools=True,
        use_best_of_s_ttc=True,
    ),
    "F5_apex_compact": dict(
        description="Compact GB10-fast Official Family 5 (D=128, K=2 loops, E=6, TabM K=8).",
        hidden_dim=128,
        max_loops=2,
        num_experts=6,
        expert_top_k=2,
        n_landmarks=12,
        n_heads=4,
        tabm_k=8,
        use_mm3_frontier=True,
        use_agentic_tools=True,
        use_best_of_s_ttc=True,
    ),
    "F5_apex_no_ttc": dict(
        description="Ablation: Official Family 5 without Best-of-5 causal TTC re-ranking.",
        hidden_dim=128,
        max_loops=2,
        num_experts=6,
        expert_top_k=2,
        n_landmarks=12,
        n_heads=4,
        tabm_k=8,
        use_mm3_frontier=True,
        use_agentic_tools=True,
        use_best_of_s_ttc=False,
    ),
    "F5_apex_no_tools": dict(
        description="Ablation: Official Family 5 without Wave-6B T1..T6 GRPO-LOTO tool block.",
        hidden_dim=128,
        max_loops=2,
        num_experts=6,
        expert_top_k=2,
        n_landmarks=12,
        n_heads=4,
        tabm_k=8,
        use_mm3_frontier=True,
        use_agentic_tools=False,
        use_best_of_s_ttc=True,
    ),
    "F5_apex_holonic": dict(
        description=(
            "Explicit Controlled Variation of Family 5 with 4-Scale MultiScaleHolonicPhaseTower "
            "(5 Cells -> N Assets -> M=24 Galaxies -> 2 Dual Hemispheres + 1 Global Universe) "
            "replacing single-scale phase demodulator while keeping base F5_apex_agentic untouched."
        ),
        hidden_dim=128,
        max_loops=3,
        num_experts=8,
        expert_top_k=2,
        n_landmarks=16,
        n_heads=4,
        tabm_k=16,
        use_mm3_frontier=True,
        use_agentic_tools=True,
        use_best_of_s_ttc=True,
        use_holonic_multiscale=True,
        holonic_n_galaxies=24,
        holonic_gamma_init=0.15,
    ),
    "F5_apex_arsenal32": dict(
        description=(
            "Explicit Controlled Variation of Family 5 equipped with MassiveQuantToolArsenal32 "
            "(8 domains x 4 = 32 vectorized market-casuistry tools, 2-stage sparse top_k=8 "
            "router + DeepSeek-V3 balance bias + GRPO-LOTO + PrecisionWeightedToolConsensus) "
            "while keeping base F5_apex_agentic 100% untouched."
        ),
        hidden_dim=128,
        max_loops=3,
        num_experts=8,
        expert_top_k=2,
        n_landmarks=16,
        n_heads=4,
        tabm_k=16,
        use_mm3_frontier=True,
        use_agentic_tools=True,
        use_best_of_s_ttc=True,
        use_arsenal32=True,
        arsenal32_top_k=8,
    ),
    "F5_apex_noise_disentangled": dict(
        description=(
            "Explicit Controlled Variation of Family 5 with Wave-7A Extreme Signal-vs-Noise "
            "Disentanglement (CausalOptimalSVShrinkage + CausalSignalNoiseVIB + "
            "DualPolarityNoiseDeadzoneLoss + RegimeGatedCausalTTC) while keeping base "
            "F5_apex_agentic 100% bit-for-bit untouched."
        ),
        hidden_dim=128,
        max_loops=3,
        num_experts=8,
        expert_top_k=2,
        n_landmarks=16,
        n_heads=4,
        tabm_k=16,
        use_mm3_frontier=True,
        use_agentic_tools=True,
        use_best_of_s_ttc=True,
        use_extreme_noise_filter=True,
        use_regime_gated_ttc=True,
    ),
}


@dataclass(frozen=True)
class MarsTitanF5Config:
    """Configuration for Official 5th TFM Family (`F5_mars_titan_apex_agentic`)."""

    variant: str = "F5_apex_agentic"
    family: str = "f5_apex_agentic"
    market: Literal["US", "CN", "CRYPTO"] = "US"
    prices_dim: int = 46
    fundamentals_dim: int = 32
    macro_dim: int = 24
    news_dim: int = 32
    charts_dim: int = 32
    physics_dim: int = 24
    context_dim: int = 12
    exposures_dim: int = 9
    rmt_dim: int = 5
    horizons: tuple[int, ...] = DEFAULT_HORIZONS
    quantile_levels: tuple[float, ...] = DEFAULT_QUANTILES
    hidden_dim: int = 128
    max_loops: int = 3
    num_experts: int = 8
    expert_top_k: int = 2
    n_landmarks: int = 16
    n_heads: int = 4
    tabm_k: int = 16
    use_dual_level_rank_input: bool = True
    use_mm3_frontier: bool = True
    use_student_t_surprise: bool = True
    use_phase_demod: bool = True
    use_holonic_multiscale: bool = False
    holonic_n_galaxies: int = 24
    holonic_gamma_init: float = 0.15
    use_ortho_factor_basis: bool = True
    use_agentic_tools: bool = True
    use_arsenal32: bool = False
    arsenal32_top_k: int = 8
    use_best_of_s_ttc: bool = True
    use_extreme_noise_filter: bool = False
    extreme_noise_sv_rank: int = 16
    extreme_noise_vib_beta: float = 1e-3
    use_regime_gated_ttc: bool = False
    # Component 4: Toggleable <8K-param TabM-mini (K=4) BatchEnsemble head (0-ULP OFF!)
    use_f5_tabm_mini_head: bool = False
    f5_tabm_mini_k: int = 4
    f5_tabm_mini_bottleneck: int = 48
    use_fused_blackwell_kernels: bool = True
    max_asset_table: int = 32768
    aum_usd: float = 50_000_000.0

    def __post_init__(self) -> None:
        if self.market not in VALID_MARKETS:
            raise ValueError(f"FM-8 invalid market {self.market!r}; must be one of {VALID_MARKETS}")
        if self.hidden_dim < 8:
            raise ValueError(f"hidden_dim must be >= 8; got {self.hidden_dim}")
        if self.max_loops < 1:
            raise ValueError(f"max_loops must be >= 1; got {self.max_loops}")
        if self.f5_tabm_mini_k < 2:
            raise ValueError(f"f5_tabm_mini_k must be >= 2; got {self.f5_tabm_mini_k}")
        if self.f5_tabm_mini_bottleneck < 4:
            raise ValueError(
                f"f5_tabm_mini_bottleneck must be >= 4; got {self.f5_tabm_mini_bottleneck}"
            )


def _resolve_f5_safe_head_count(hidden_dim: int, requested_heads: int) -> int:
    """Resolve F5 `n_heads` keeping `2 <= head_dim <= 128` and `hidden_dim % (2*n_heads) == 0`."""
    d = int(hidden_dim)
    req = max(1, int(requested_heads))
    if d % (2 * req) == 0 and 2 <= (d // req) <= 128:
        return req
    even_divisors = [h for h in range(1, d + 1) if d % (2 * h) == 0 and 2 <= (d // h) <= 128]
    if even_divisors:
        return min(even_divisors, key=lambda h: (abs((d // h) - 64), h))
    divisors = [h for h in range(1, d + 1) if d % h == 0 and (d // h) <= 128]
    if divisors:
        return min(divisors, key=lambda h: (abs((d // h) - 64), h))
    return 1


class MarsTitanF5ApexAgentic(nn.Module):
    """Official 5th TFM Family (`F5_mars_titan_apex_agentic`).

    Drop-in compatible with `MMARRSMultiTaskLoss`, `TailMonotonicRankLoss`,
    `CautiousOrthoGradOptimizerWrapper.from_mup`, `step_matured` (both BPTT train and
    causal eval TTC), `detach_state`, `reset_memory`, and `stage6_super_champion_cert_lab.py`.
    """

    def __init__(self, config: MarsTitanF5Config) -> None:
        super().__init__()
        self.config = config
        d = int(config.hidden_dim)
        n_heads_eff = _resolve_f5_safe_head_count(d, config.n_heads)

        # Pillar 1 + Backbone Core: M7 3-Memory Causal MARS-TITAN v4 (FHRR-PI + mHC + Google DCA)
        core_cfg = MarsTitan3MemConfig(
            arm="M7_mars_titan_v4_crown",
            family="f5_apex_agentic",
            market=config.market,
            prices_dim=config.prices_dim,
            fundamentals_dim=config.fundamentals_dim,
            macro_dim=config.macro_dim,
            news_dim=config.news_dim,
            charts_dim=config.charts_dim,
            physics_dim=config.physics_dim,
            context_dim=config.context_dim,
            exposures_dim=config.exposures_dim,
            rmt_dim=config.rmt_dim,
            horizons=config.horizons,
            quantile_levels=config.quantile_levels,
            hidden_dim=d,
            n_heads=n_heads_eff,
            n_landmarks=config.n_landmarks,
            max_loops=config.max_loops,
            tabm_k=config.tabm_k,
            use_dual_level_rank_input=config.use_dual_level_rank_input,
            use_set_modality_fusion=True,
            use_f2_unitary_fhrr_pi=True,
            use_3mem_delta_erasure=True,
            use_3mem_causal_consolidation=True,
            use_3mem_peer_coldstart=True,
            w_mem_ortho=0.02,
            use_f3_diffx_loops_routing=True,
            use_google_dca_qkv_3mem=True,
            use_f3_counterfactual_stress=False,
            use_f4_quant_tool_adapter=True,
            use_fused_blackwell_kernels=config.use_fused_blackwell_kernels,
        )
        self.core = MarsTitanThreeMemoryV3(core_cfg)
        # Alias for automatic BPTT trainer detection
        self.neuromod_memory = self.core.memory_bank

        # Pillar 5a: Extreme 5-Modality Fusion (`MM3_full_cm_align_drop`)
        mm3_cfg = None
        if config.use_mm3_frontier and n_heads_eff != 4 and d % n_heads_eff == 0:
            from dataclasses import replace as _dc_replace

            from .multimodal_frontier_sota import MultimodalFrontierConfig

            mm3_cfg = _dc_replace(
                MultimodalFrontierConfig.from_arm("MM3_full_cm_align_drop", hidden_dim=d),
                n_heads=int(n_heads_eff),
            )
        self._mm3_handle = (
            attach_multimodal_frontier_to_model(
                self.core, "mars_titan_3mem", arm="MM3_full_cm_align_drop", config=mm3_cfg
            )
            if config.use_mm3_frontier
            else None
        )

        # Pillar 1b: Causal Student-t Spectral Surprise Gate on 3-Memory matured writes
        # (keeps `matured_error` unscaled per #483 P1-2!)
        self._surprise_handle = (
            attach_student_t_surprise_gate(self.core) if config.use_student_t_surprise else None
        )

        # Pillar 2a: Sparse Loss-Free Sigmoid Factor MoE replacing dense trunk_ffn
        moe = SigmoidLossFreeFactorMoE(
            hidden_dim=d,
            context_dim=config.context_dim,
            n_shared_experts=1,
            n_routed_experts=config.num_experts,
            top_k=config.expert_top_k,
            use_sparse_dispatch=(config.num_experts >= 8),
        )
        self.moe_trunk = _F5MoETrunkWrapper(moe)
        self.core.trunk_ffn = self.moe_trunk  # type: ignore[assignment]

        # Pillar 2b: Polar-Orthogonalized DiffX Factor Basis (`OrthogonalFactorBasisAdapter`)
        self.ortho_factor_basis: OrthogonalFactorBasisAdapter | None = (
            OrthogonalFactorBasisAdapter(ns_steps=2, alpha_init=0.5)
            if (config.use_ortho_factor_basis and self.core.diff_xasset_attn is not None)
            else None
        )

        # Pillar 2c + 5b: SO(2) Phase Demod (or Holonic Tower) + WhitenedOrthoAlphaHead
        whitened_head = WhitenedOrthoAlphaHead(
            hidden_dim=d,
            horizons=config.horizons,
            quantile_levels=config.quantile_levels,
            exposures_dim=config.exposures_dim,
            ortho_k=config.tabm_k,
            n_landmarks=max(8, min(config.n_landmarks, 16)),
        )
        holonic_tower = (
            MultiScaleHolonicPhaseTower(
                HolonicMultiScaleConfig(
                    hidden_dim=d,
                    n_galaxies=int(config.holonic_n_galaxies),
                    gamma_init=float(config.holonic_gamma_init),
                )
            )
            if config.use_holonic_multiscale
            else None
        )
        phase_demod = (
            CrossSectionalPhaseDemodulator(hidden_dim=d, gamma_init=0.15)
            if (config.use_phase_demod and holonic_tower is None)
            else None
        )
        tabm_mini_head = (
            _F5TabMMiniHead(
                hidden_dim=d,
                n_horizons=len(config.horizons),
                k=int(config.f5_tabm_mini_k),
                bottleneck=int(config.f5_tabm_mini_bottleneck),
            )
            if config.use_f5_tabm_mini_head
            else None
        )
        self.f5_head = _F5PhaseDemodHead(
            whitened_head,
            phase_demod,
            holonic_tower=holonic_tower,
            tabm_mini_head=tabm_mini_head,
        )
        self.core.head = self.f5_head  # type: ignore[assignment]

        # Pillar 3: Agentic Tool-Using Core (Wave-6B T1..T6 + optional Massive 32-Tool Arsenal)
        self.agentic_tools: AgenticToolConsensusBlock | None = (
            AgenticToolConsensusBlock(
                hidden_dim=d,
                context_dim=config.context_dim,
                n_horizons=len(config.horizons),
                market=config.market,
                aum_usd=config.aum_usd,
            )
            if config.use_agentic_tools
            else None
        )
        self.arsenal32: MassiveQuantToolArsenal32 | None = (
            MassiveQuantToolArsenal32(
                MassiveArsenal32Config(
                    hidden_dim=d,
                    context_dim=config.context_dim,
                    n_horizons=len(config.horizons),
                    market=config.market,
                    top_k=int(config.arsenal32_top_k),
                )
            )
            if config.use_arsenal32
            else None
        )

        # Pillar 4: Genuine Causal Test-Time Computing (EpistemicLoopSimplex + Best-of-5 TTC)
        self.loop_simplex = EpistemicLoopSimplex(context_dim=config.context_dim)
        self.ttc_verifier: CausalBestOfSTTCVerifier | None = (
            CausalBestOfSTTCVerifier(aum_usd=config.aum_usd) if config.use_best_of_s_ttc else None
        )

        # Wave-7A Opt-In Modules (strictly None when flags=False -> 0 RNG / 0 param impact!)
        self.extreme_sv_shrinkage: CausalOptimalSVShrinkage | None = (
            CausalOptimalSVShrinkage(
                hidden_dim=d,
                config=OptimalSVShrinkageConfig(max_rank=min(d, int(config.extreme_noise_sv_rank))),
            )
            if config.use_extreme_noise_filter
            else None
        )
        self.extreme_vib: CausalSignalNoiseVIB | None = (
            CausalSignalNoiseVIB(
                hidden_dim=d,
                config=SignalNoiseVIBConfig(
                    beta_kl=float(config.extreme_noise_vib_beta),
                    market=config.market,
                    aum_usd=config.aum_usd,
                ),
            )
            if config.use_extreme_noise_filter
            else None
        )
        self.noise_deadzone_loss: DualPolarityNoiseDeadzoneLoss | None = (
            DualPolarityNoiseDeadzoneLoss(
                hidden_dim=d,
                market=config.market,
                aum_usd=config.aum_usd,
            )
            if config.use_extreme_noise_filter
            else None
        )
        self.regime_ttc_gate: RegimeGatedCausalTTC | None = (
            RegimeGatedCausalTTC()
            if (config.use_regime_gated_ttc and config.use_best_of_s_ttc)
            else None
        )

    @torch.no_grad()
    def reset_memory(self) -> None:
        """Reset episodic session & causal tool buffers while preserving learned GRPO-LOTO prior."""
        self.core.reset_memory()
        if self.agentic_tools is not None:
            self.agentic_tools.market_tools.reset_causal_buffers()
        if self.regime_ttc_gate is not None:
            self.regime_ttc_gate.reset_causal_state()
        if self.f5_head.holonic_tower is not None:
            self.f5_head.holonic_tower.reset_memory()
        if self.arsenal32 is not None:
            self.arsenal32.reset_memory()

    @torch.no_grad()
    def reset_grpo_loto_prior(self) -> None:
        """Explicitly clear learned GRPO-LOTO tool advantage prior (for fresh training runs)."""
        if self.agentic_tools is not None:
            self.agentic_tools.grpo_loto_prior_bias.zero_()
            self.agentic_tools.grpo_loto_updates.zero_()
        if self.arsenal32 is not None:
            self.arsenal32.reset_grpo_loto_prior()

    @torch.no_grad()
    def update_spectral_buffers(self) -> None:
        return None

    @staticmethod
    def detach_state(state: dict[str, object] | None) -> dict[str, object] | None:
        return MarsTitanThreeMemoryV3.detach_state(state)

    def agc_excluded_param_ids(self) -> frozenset[int]:
        """Return exact `id(param)` set for `[ROI #4]` `exclude_f4` AGC router protection."""
        excl: set[int] = set()
        if self.agentic_tools is not None:
            for p in self.agentic_tools.parameters():
                excl.add(id(p))
        if self.arsenal32 is not None:
            for p in self.arsenal32.parameters():
                excl.add(id(p))
        qta = getattr(self.core, "quant_tool_adapter", None)
        if qta is not None:
            for p in qta.parameters():
                excl.add(id(p))
        for pname, p in self.core.named_parameters():
            lname = pname.lower()
            if "router" in lname or "quant_tool_adapter" in lname or "tool_gate" in lname:
                excl.add(id(p))
        for pname, p in self.moe_trunk.moe.named_parameters():
            lname = pname.lower()
            if "router" in lname or "gate" in lname:
                excl.add(id(p))
        return frozenset(excl)

    def forward_session(
        self,
        batch: dict[str, Tensor],
        state: dict[str, object] | None = None,
        *,
        enable_early_exit: bool | None = None,
        v15_coupling: Any | None = None,
        v15_context: Any | None = None,
        v15_unified_horizon_head: nn.Module | None = None,
        v15_factor_bridge: Any | None = None,
        v15_factors: Tensor | None = None,
        v15_factor_mask: Tensor | None = None,
    ) -> dict[str, Any]:
        """Strictly causal single-session forward pass across all 5 pillars (0 syncs)."""
        prices_raw = batch["prices"]
        n_assets = int(prices_raw.shape[0])
        raw_fm8 = batch.get("fm8_partition_ids")
        if not isinstance(raw_fm8, Tensor):
            raw_fm8 = batch.get("fm8_partition_id")
        fm8_from_batch = isinstance(raw_fm8, Tensor)
        if not fm8_from_batch and v15_context is not None and n_assets > 0:
            if v15_coupling is not None or v15_factor_bridge is not None:
                from mars_titan.v15.tier_b.intra_family_deep_coupling import (
                    is_v15_coupling_active,
                    is_v15_factor_bridge_active,
                )

                v15_disabled = not (
                    is_v15_coupling_active(v15_coupling, v15_context)
                    or is_v15_factor_bridge_active(v15_factor_bridge, v15_factors)
                )
            else:
                v15_disabled = getattr(v15_context, "enabled", True) is False
            if not v15_disabled and getattr(v15_context, "fm8_partition_id", None) is not None:
                from mars_titan.v15.tier_b.intra_family_deep_coupling import (
                    extract_v15_fm8_partition_ids,
                )

                raw_fm8 = extract_v15_fm8_partition_ids(v15_context, batch)
        if isinstance(raw_fm8, Tensor) and n_assets > 0:
            return self._forward_session_fm8_isolated(
                batch,
                raw_fm8,
                fm8_from_batch=fm8_from_batch,
                state=state,
                enable_early_exit=enable_early_exit,
                v15_coupling=v15_coupling,
                v15_context=v15_context,
                v15_unified_horizon_head=v15_unified_horizon_head,
                v15_factor_bridge=v15_factor_bridge,
                v15_factors=v15_factors,
                v15_factor_mask=v15_factor_mask,
            )
        return self._forward_session_single(
            batch,
            state=state,
            enable_early_exit=enable_early_exit,
            v15_coupling=v15_coupling,
            v15_context=v15_context,
            v15_unified_horizon_head=v15_unified_horizon_head,
            v15_factor_bridge=v15_factor_bridge,
            v15_factors=v15_factors,
            v15_factor_mask=v15_factor_mask,
        )

    def _forward_session_fm8_isolated(
        self,
        batch: dict[str, Tensor],
        fm8_ids: Tensor,
        *,
        fm8_from_batch: bool = True,
        state: dict[str, object] | None = None,
        enable_early_exit: bool | None = None,
        v15_coupling: Any | None = None,
        v15_context: Any | None = None,
        v15_unified_horizon_head: nn.Module | None = None,
        v15_factor_bridge: Any | None = None,
        v15_factors: Tensor | None = None,
        v15_factor_mask: Tensor | None = None,
    ) -> dict[str, Any]:
        """Exact `0.000e+00` cross-bucket FM-8 isolation across all 5 pillars (`0` host syncs)."""
        from .granular_heads import _prepare_fm8_buckets

        prices_raw = batch["prices"]
        n_assets = int(prices_raw.shape[0])
        device, dtype = prices_raw.device, prices_raw.dtype
        _, valid_p, p_safe = _prepare_fm8_buckets(fm8_ids, n_assets, device)

        raw_ctx = batch.get("high_snr_context", batch.get("context"))
        ctx_clean = (
            _sanitize(raw_ctx.to(device=device, dtype=dtype), clip=8.0)
            if isinstance(raw_ctx, Tensor) and int(raw_ctx.shape[0]) == n_assets
            else torch.zeros((n_assets, self.config.context_dim), device=device, dtype=dtype)
        )
        neg_one_p = torch.full((n_assets,), -1, device=device, dtype=torch.int64)
        fm8_raw = fm8_ids.to(device=device, dtype=torch.int64).reshape(-1)
        signed_ints = (torch.int8, torch.int16, torch.int32, torch.int64)
        state_id_keys = frozenset(
            {"last_asset_ids", "last_tool_w_prev_ids", "last_f5_prev_asset_ids", "last_fm8_ids"}
        )
        per_session_state_keys = frozenset(
            {
                "last_tool_w_prev",
                "last_tool_w_prev_ids",
                "last_x0",
                "last_regime_vec",
                "last_mod_mask",
                "last_ctx",
                "last_epistemic_err",
                "last_asset_ids",
                "last_fm8_ids",
                "last_f5_spec_alphas",
                "last_f5_prev_asset_ids",
                "last_f5_arsenal32_prev_alpha",
                "last_f5_extreme_prev_alpha",
                "last_f5_arsenal32_spec_alphas",
            }
        )
        non_asset_keys = frozenset(
            {
                "ttc_candidate_weights",
                "ttc_candidate_scores",
                "f5_tool_global_vec",
                "tool_global_vec",
                "last_tool_loads",
                "tool_loads",
                "moe_expert_loads",
                "expert_loads",
                "arsenal32_domain_loads",
                "domain_loads",
                "regime_probs",
                "macro_regime_probs",
                "partition_gross_budgets",
                "partition_gross",
                "partition_exposures",
                "active_mod_frac",
            }
        )
        w_tot64 = valid_p.to(dtype=torch.float64).sum()
        w_tot_denom = w_tot64.clamp_min(1.0)
        has_any = valid_p.any()

        v15_has_ctx_route = v15_coupling is not None or v15_factor_bridge is not None
        prev_fm8_state = (
            state.get("last_fm8_ids")
            if isinstance(state, dict) and isinstance(state.get("last_fm8_ids"), Tensor)
            else None
        )
        prev_fm8_dev = (
            prev_fm8_state.detach().to(device=device, dtype=torch.int64).reshape(-1)
            if prev_fm8_state is not None
            else None
        )

        def _mask_view(mask_1d: Tensor, target: Tensor) -> Tensor:
            return mask_1d.view((int(mask_1d.shape[0]),) + (1,) * (target.ndim - 1))

        def _isolate_input_state(code_val: int, mask_cur: Tensor) -> dict[str, object] | None:
            if not isinstance(state, dict):
                return None
            if prev_fm8_dev is not None and int(prev_fm8_dev.numel()) > 0:
                p_mask = prev_fm8_dev == code_val
                p_len = int(prev_fm8_dev.shape[0])
            else:
                p_mask = mask_cur
                p_len = n_assets
            st_c: dict[str, object] = {}
            for sk, sv in state.items():
                if (
                    sk in per_session_state_keys
                    and isinstance(sv, Tensor)
                    and sv.ndim >= 1
                    and int(sv.shape[0]) == p_len
                ):
                    mv_s = _mask_view(p_mask.to(device=sv.device), sv)
                    if sk in state_id_keys and sv.dtype in signed_ints:
                        st_c[sk] = torch.where(mv_s, sv, torch.full_like(sv, -1))
                    else:
                        st_c[sk] = torch.where(mv_s, sv, torch.zeros_like(sv))
                else:
                    st_c[sk] = sv
            return st_c

        def _merge_tree(
            acc: Any,
            cur: Any,
            mask_1d: Tensor,
            has_bucket: Tensor,
            w_bucket64: Tensor,
            *,
            in_state: bool = False,
            key_name: str = "",
        ) -> Any:
            if isinstance(cur, Tensor):
                if (
                    cur.ndim >= 1
                    and int(cur.shape[0]) == n_assets
                    and key_name not in non_asset_keys
                ):
                    mv = _mask_view(mask_1d, cur)
                    if acc is None:
                        if in_state and key_name in state_id_keys and cur.dtype in signed_ints:
                            return torch.where(mv, cur, torch.full_like(cur, -1))
                        return torch.where(mv, cur, torch.zeros_like(cur))
                    return torch.where(mv, cur, acc)
                if cur.is_floating_point():
                    coeff = (w_bucket64 / w_tot_denom).to(dtype=cur.dtype)
                    term = torch.where(has_bucket, coeff * cur, torch.zeros_like(cur))
                    if acc is None:
                        return term
                    if acc.shape == cur.shape:
                        return acc + term
                    return acc
                if acc is None:
                    return torch.where(has_bucket, cur, torch.zeros_like(cur))
                if acc.shape == cur.shape:
                    return torch.where(has_bucket, cur, acc)
                return acc
            if isinstance(cur, dict):
                if acc is None:
                    return {
                        k: _merge_tree(
                            None,
                            v,
                            mask_1d,
                            has_bucket,
                            w_bucket64,
                            in_state=(in_state or k == "state"),
                            key_name=k,
                        )
                        for k, v in cur.items()
                    }
                merged: dict[str, Any] = {}
                for k, v in cur.items():
                    merged[k] = _merge_tree(
                        acc.get(k),
                        v,
                        mask_1d,
                        has_bucket,
                        w_bucket64,
                        in_state=(in_state or k == "state"),
                        key_name=k,
                    )
                return merged
            if is_dataclass(cur) and not isinstance(cur, type):
                if acc is None or type(acc) is not type(cur):
                    return replace(
                        cur,
                        **{
                            f.name: _merge_tree(
                                None,
                                getattr(cur, f.name),
                                mask_1d,
                                has_bucket,
                                w_bucket64,
                                in_state=in_state,
                                key_name=f.name,
                            )
                            for f in fields(cur)
                        },
                    )
                return replace(
                    cur,
                    **{
                        f.name: _merge_tree(
                            getattr(acc, f.name),
                            getattr(cur, f.name),
                            mask_1d,
                            has_bucket,
                            w_bucket64,
                            in_state=in_state,
                            key_name=f.name,
                        )
                        for f in fields(cur)
                    },
                )
            if isinstance(cur, list):
                if acc is None:
                    return [
                        _merge_tree(None, v, mask_1d, has_bucket, w_bucket64, in_state=in_state)
                        for v in cur
                    ]
                if len(acc) == len(cur):
                    return [
                        _merge_tree(a_i, c_i, mask_1d, has_bucket, w_bucket64, in_state=in_state)
                        for a_i, c_i in zip(acc, cur, strict=True)
                    ]
                return cur
            if isinstance(cur, tuple):
                if acc is None:
                    return tuple(
                        _merge_tree(None, v, mask_1d, has_bucket, w_bucket64, in_state=in_state)
                        for v in cur
                    )
                if isinstance(acc, tuple) and len(acc) == len(cur):
                    return tuple(
                        _merge_tree(a_i, c_i, mask_1d, has_bucket, w_bucket64, in_state=in_state)
                        for a_i, c_i in zip(acc, cur, strict=True)
                    )
                return cur
            return cur if acc is None else acc

        ctx_entry = _F5_KNOWN_ACTIVE_FM8_CODES.get()
        hint_codes: tuple[int, ...] | None = ctx_entry[0] if ctx_entry is not None else None
        hint_pure_single: bool = bool(ctx_entry[1]) if ctx_entry is not None else False

        cpu_raw_set: set[int] | None = (
            _extract_cpu_int_set_zero_sync(fm8_raw) if device.type == "cpu" else None
        )
        has_prev_fm8 = prev_fm8_dev is not None and int(prev_fm8_dev.numel()) > 0
        cpu_prev_set: set[int] | None = (
            _extract_cpu_int_set_zero_sync(prev_fm8_dev)
            if (has_prev_fm8 and prev_fm8_dev is not None and prev_fm8_dev.device.type == "cpu")
            else (set() if not has_prev_fm8 else None)
        )

        run_bucket_loop = True
        run_legacy_pass = bool(not fm8_from_batch and v15_has_ctx_route)

        if cpu_raw_set is not None:
            found_legal = tuple(c for c in _FM8_LEGAL_CODES if c in cpu_raw_set)
            if hint_codes is not None:
                if not set(found_legal).issubset(set(hint_codes)):
                    raise ValueError(
                        "FM-8 hint mismatch in f5_known_active_fm8_codes_context: active legal "
                        f"codes {found_legal} exceed hinted codes {hint_codes}"
                    )
                if hint_pure_single:
                    expected_single = {int(hint_codes[0])}
                    if cpu_raw_set != expected_single or (
                        cpu_prev_set is not None
                        and len(cpu_prev_set) > 0
                        and cpu_prev_set != expected_single
                    ):
                        raise ValueError(
                            "FM-8 pure_single_unmasked contract violated in "
                            f"f5_known_active_fm8_codes_context: raw_codes={sorted(cpu_raw_set)}, "
                            f"prev_codes="
                            f"{sorted(cpu_prev_set) if cpu_prev_set is not None else None}, "
                            f"expected={hint_codes}"
                        )
            active_codes: tuple[int, ...] = (
                found_legal if len(found_legal) > 0 else (_FM8_LEGAL_CODES[0],)
            )
            if run_legacy_pass and cpu_prev_set is not None:
                is_pure_single_legal = (
                    n_assets > 0
                    and len(cpu_raw_set) == 1
                    and len(found_legal) == 1
                    and (len(cpu_prev_set) == 0 or cpu_prev_set == cpu_raw_set)
                )
                if is_pure_single_legal:
                    run_bucket_loop = False
                else:
                    run_legacy_pass = False
        elif hint_codes is not None:
            active_codes = hint_codes
            if run_legacy_pass and hint_pure_single and len(hint_codes) == 1 and n_assets > 0:
                run_bucket_loop = False
        else:
            active_codes = _FM8_LEGAL_CODES

        merged_out: dict[str, Any] | None = None
        moe_loads_acc: Tensor | None = None
        active_mod_frac_acc: Tensor | None = None

        if run_bucket_loop:
            for code in active_codes:
                mask_c = valid_p & (p_safe == code)
                has_c = mask_c.any()
                w_c64 = mask_c.to(dtype=torch.float64).sum()
                alt_code = 18 if code != 18 else 17
                alt_code_t = torch.full((n_assets,), alt_code, device=device, dtype=torch.int64)
                fm8_v15_c = torch.where(
                    mask_c,
                    p_safe,
                    torch.where(valid_p | (fm8_raw == -1), alt_code_t, fm8_raw),
                )
                batch_c: dict[str, Tensor] = {}
                for k, val in batch.items():
                    if not isinstance(val, Tensor):
                        batch_c[k] = val
                        continue
                    if k in ("fm8_partition_ids", "fm8_partition_id"):
                        batch_c[k] = fm8_v15_c
                    elif val.ndim >= 1 and int(val.shape[0]) == n_assets:
                        mv = _mask_view(mask_c, val)
                        if (
                            k in ("asset_ids", "era_tags", "modality_mask", "modality_present")
                            and val.dtype in signed_ints
                        ):
                            batch_c[k] = torch.where(mv, val, torch.full_like(val, -1))
                        else:
                            batch_c[k] = torch.where(mv, val, torch.zeros_like(val))
                    else:
                        batch_c[k] = val
                if not fm8_from_batch:
                    batch_c["fm8_partition_ids"] = fm8_v15_c

                v15_factors_c = (
                    torch.where(
                        _mask_view(mask_c, v15_factors), v15_factors, torch.zeros_like(v15_factors)
                    )
                    if isinstance(v15_factors, Tensor)
                    and v15_factors.ndim >= 1
                    and int(v15_factors.shape[0]) == n_assets
                    else v15_factors
                )
                v15_fmask_c = (
                    torch.where(
                        _mask_view(mask_c, v15_factor_mask),
                        v15_factor_mask,
                        torch.zeros_like(v15_factor_mask),
                    )
                    if isinstance(v15_factor_mask, Tensor)
                    and v15_factor_mask.ndim >= 1
                    and int(v15_factor_mask.shape[0]) == n_assets
                    else v15_factor_mask
                )

                state_c = _isolate_input_state(code, mask_c)
                post_info: dict[str, Any] = {}
                out_c = self._forward_session_single(
                    batch_c,
                    state=state_c,
                    enable_early_exit=enable_early_exit,
                    v15_coupling=v15_coupling,
                    v15_context=v15_context,
                    v15_unified_horizon_head=v15_unified_horizon_head,
                    v15_factor_bridge=v15_factor_bridge,
                    v15_factors=v15_factors_c,
                    v15_factor_mask=v15_fmask_c,
                    fm8_active_mask=mask_c,
                    fm8_ids_for_submodules=None,
                    fm8_ids_for_v15=fm8_v15_c,
                    update_persistent_buffers=False,
                    _post_update_sink=post_info if self.training else None,
                )
                if self.training:
                    loads_c = post_info.get("moe_expert_loads")
                    if isinstance(loads_c, Tensor):
                        coeff_l = (w_c64 / w_tot_denom).to(dtype=loads_c.dtype)
                        term_l = torch.where(has_c, coeff_l * loads_c, torch.zeros_like(loads_c))
                        moe_loads_acc = (
                            term_l if moe_loads_acc is None else (moe_loads_acc + term_l)
                        )
                    amf_c = post_info.get("active_mod_frac")
                    if isinstance(amf_c, Tensor):
                        coeff_m = (w_c64 / w_tot_denom).to(dtype=amf_c.dtype)
                        term_m = torch.where(has_c, coeff_m * amf_c, torch.zeros_like(amf_c))
                        active_mod_frac_acc = (
                            term_m
                            if active_mod_frac_acc is None
                            else (active_mod_frac_acc + term_m)
                        )
                merged_out = _merge_tree(merged_out, out_c, mask_c, has_c, w_c64)

        if run_legacy_pass:
            all_in_single = valid_p.all() & (p_safe == p_safe[:1]).all()
            if prev_fm8_dev is not None and int(prev_fm8_dev.numel()) > 0 and n_assets > 0:
                all_in_single = all_in_single & (prev_fm8_dev == p_safe[:1]).all()
            fm8_v15_leg = torch.where(
                valid_p,
                p_safe,
                torch.where(
                    fm8_raw == -1,
                    torch.full((n_assets,), 17, device=device, dtype=torch.int64),
                    fm8_raw,
                ),
            )
            batch_leg: dict[str, Tensor] = {}
            for k, val in batch.items():
                if not isinstance(val, Tensor):
                    batch_leg[k] = val
                elif (
                    k in ("asset_ids", "era_tags", "modality_mask", "modality_present")
                    and val.dtype in signed_ints
                ):
                    batch_leg[k] = torch.where(
                        all_in_single.to(device=val.device), val, torch.full_like(val, -1)
                    )
                else:
                    batch_leg[k] = torch.where(
                        all_in_single.to(device=val.device), val, torch.zeros_like(val)
                    )
            v15_factors_leg = (
                torch.where(
                    all_in_single.to(device=v15_factors.device),
                    v15_factors,
                    torch.zeros_like(v15_factors),
                )
                if isinstance(v15_factors, Tensor)
                else v15_factors
            )
            v15_fmask_leg = (
                torch.where(
                    all_in_single.to(device=v15_factor_mask.device),
                    v15_factor_mask,
                    torch.zeros_like(v15_factor_mask),
                )
                if isinstance(v15_factor_mask, Tensor)
                else v15_factor_mask
            )
            state_leg: dict[str, object] | None = None
            if isinstance(state, dict):
                state_leg = {}
                for sk, sv in state.items():
                    if isinstance(sv, Tensor):
                        if sk in state_id_keys and sv.dtype in signed_ints:
                            state_leg[sk] = torch.where(
                                all_in_single.to(device=sv.device), sv, torch.full_like(sv, -1)
                            )
                        else:
                            state_leg[sk] = torch.where(
                                all_in_single.to(device=sv.device), sv, torch.zeros_like(sv)
                            )
                    else:
                        state_leg[sk] = sv
            post_info_leg: dict[str, Any] = {}
            out_legacy = self._forward_session_single(
                batch_leg,
                state=state_leg,
                enable_early_exit=enable_early_exit,
                v15_coupling=v15_coupling,
                v15_context=v15_context,
                v15_unified_horizon_head=v15_unified_horizon_head,
                v15_factor_bridge=v15_factor_bridge,
                v15_factors=v15_factors_leg,
                v15_factor_mask=v15_fmask_leg,
                fm8_active_mask=None,
                fm8_ids_for_submodules=None,
                fm8_ids_for_v15=fm8_v15_leg,
                update_persistent_buffers=False,
                _post_update_sink=post_info_leg if self.training else None,
            )

            if merged_out is None:
                merged_out = out_legacy
                if self.training:
                    loads_leg = post_info_leg.get("moe_expert_loads")
                    if isinstance(loads_leg, Tensor):
                        moe_loads_acc = loads_leg
                    amf_leg = post_info_leg.get("active_mod_frac")
                    if isinstance(amf_leg, Tensor):
                        active_mod_frac_acc = amf_leg
            else:

                def _select_tree(cond: Tensor, leg: Any, mrg: Any) -> Any:
                    if isinstance(leg, Tensor) and isinstance(mrg, Tensor):
                        if leg.shape == mrg.shape and leg.dtype == mrg.dtype:
                            return torch.where(cond.to(device=leg.device), leg, mrg)
                        return mrg
                    if isinstance(leg, dict) and isinstance(mrg, dict):
                        return {
                            k: _select_tree(cond, leg[k], mrg[k]) if k in leg else mrg[k]
                            for k in mrg
                        }
                    if is_dataclass(mrg) and not isinstance(mrg, type) and type(leg) is type(mrg):
                        return replace(
                            mrg,
                            **{
                                f.name: _select_tree(
                                    cond, getattr(leg, f.name), getattr(mrg, f.name)
                                )
                                for f in fields(mrg)
                            },
                        )
                    if isinstance(leg, list) and isinstance(mrg, list) and len(leg) == len(mrg):
                        return [
                            _select_tree(cond, a_i, b_i) for a_i, b_i in zip(leg, mrg, strict=True)
                        ]
                    if isinstance(leg, tuple) and isinstance(mrg, tuple) and len(leg) == len(mrg):
                        return tuple(
                            _select_tree(cond, a_i, b_i) for a_i, b_i in zip(leg, mrg, strict=True)
                        )
                    return mrg

                merged_out = _select_tree(all_in_single, out_legacy, merged_out)
                if self.training:
                    loads_leg = post_info_leg.get("moe_expert_loads")
                    if isinstance(loads_leg, Tensor) and moe_loads_acc is not None:
                        moe_loads_acc = torch.where(
                            all_in_single.to(device=loads_leg.device), loads_leg, moe_loads_acc
                        )
                    amf_leg = post_info_leg.get("active_mod_frac")
                    if isinstance(amf_leg, Tensor) and active_mod_frac_acc is not None:
                        active_mod_frac_acc = torch.where(
                            all_in_single.to(device=amf_leg.device), amf_leg, active_mod_frac_acc
                        )

        if merged_out is None:
            raise RuntimeError("Invariant violation: merged_out is None")

        # Finalize canonical merged state keys cleanly (zero empty-bucket wipe!)
        st_merged = merged_out.get("state")
        if isinstance(st_merged, dict):
            st_merged["last_fm8_ids"] = torch.where(valid_p, p_safe, neg_one_p).detach()
            st_merged["last_batch_prices_id"] = id(prices_raw)

        # Commit detached causal persistent buffer updates ONCE after all 9 buckets complete
        # (NEVER touches t5_conformal.cal_quantile_90 or any buffer saved in autograd; +1 step!)
        if self.training:
            with torch.no_grad():
                if moe_loads_acc is not None:
                    pre_rb = self.moe_trunk.moe.router_balance_bias.detach().clone()
                    self.moe_trunk.moe.update_balance_bias(moe_loads_acc)
                    self.moe_trunk.moe.router_balance_bias.copy_(
                        torch.where(has_any, self.moe_trunk.moe.router_balance_bias, pre_rb)
                    )
                if self.agentic_tools is not None:
                    mt = self.agentic_tools.market_tools
                    upd_bufs = [
                        (b, b.detach().clone())
                        for name, b in mt.named_buffers()
                        if name.startswith("t3_turbulence.") or name.startswith("t4_modality.")
                    ]
                    r_dim = mt.t3_turbulence.regime_dim
                    ctx_f = ctx_clean.detach().float()
                    if int(ctx_f.shape[-1]) >= r_dim:
                        ctx_reg = ctx_f[:, :r_dim]
                    else:
                        ctx_reg = torch.cat(
                            (
                                ctx_f,
                                torch.zeros(
                                    (n_assets, r_dim - int(ctx_f.shape[-1])),
                                    device=device,
                                    dtype=torch.float32,
                                ),
                            ),
                            dim=-1,
                        )
                    vf = valid_p.to(dtype=torch.float32)
                    reg_all = (ctx_reg * vf.unsqueeze(-1)).sum(dim=0, keepdim=True) / (
                        vf.sum().clamp_min(1.0)
                    )
                    vp_m = merged_out["vol_pred"].detach().float()
                    v1 = vp_m[:, 0] if vp_m.ndim >= 2 else vp_m.reshape(n_assets)
                    v1 = _sanitize(v1, fill=0.02).clamp(1e-4, 1.0)
                    amf = (
                        active_mod_frac_acc.reshape(1)
                        if active_mod_frac_acc is not None
                        else torch.ones((1,), device=device, dtype=torch.float32)
                    )
                    mt.update_causal_buffers(
                        regime_features=reg_all,
                        vol=v1.unsqueeze(0),
                        asset_mask=vf.unsqueeze(0),
                        active_mod_frac=amf,
                    )
                    for b_ref, b_pre in upd_bufs:
                        b_ref.copy_(torch.where(has_any, b_ref, b_pre))
                if (
                    self.f5_head.holonic_tower is not None
                    and self.f5_head.holonic_tower.use_phase_persistence
                ):
                    ht_snaps = [
                        (b, b.detach().clone())
                        for _, b in self.f5_head.holonic_tower.named_buffers()
                    ]
                    raw_mm_p = batch.get("modality_mask")
                    if not isinstance(raw_mm_p, Tensor):
                        raw_mm_p = batch.get("modality_present")
                    self.f5_head.holonic_tower(
                        merged_out["final_hidden"].detach(),
                        modality_mask=raw_mm_p if isinstance(raw_mm_p, Tensor) else None,
                        update_persistence=True,
                    )
                    for b_ref, b_pre in ht_snaps:
                        b_ref.copy_(torch.where(has_any, b_ref, b_pre))
                if self.arsenal32 is not None:
                    a32_snaps = [(b, b.detach().clone()) for _, b in self.arsenal32.named_buffers()]
                    self.arsenal32(
                        merged_out["final_hidden"].detach(),
                        batch=batch,
                        context=ctx_clean.detach(),
                        update_balance_bias=True,
                        update_domain_inertia=True,
                    )
                    for b_ref, b_pre in a32_snaps:
                        b_ref.copy_(torch.where(has_any, b_ref, b_pre))
                if self.regime_ttc_gate is not None:
                    rg_snaps = [
                        (b, b.detach().clone()) for _, b in self.regime_ttc_gate.named_buffers()
                    ]
                    vp_g = merged_out["vol_pred"].detach()
                    ep_g = merged_out["epistemic_error"].detach()
                    a_g = merged_out["alpha"].detach()
                    self.regime_ttc_gate(
                        alpha_base=a_g,
                        alpha_ttc=a_g,
                        epist_err=ep_g,
                        vol_pred=vp_g,
                        ttc_epistemic_delta=torch.zeros((n_assets, 1), device=device, dtype=dtype),
                        ttc_epistemic_var=torch.zeros((n_assets,), device=device, dtype=dtype),
                        update_ema=True,
                    )
                    for b_ref, b_pre in rg_snaps:
                        b_ref.copy_(torch.where(has_any, b_ref, b_pre))

        return merged_out

    def _forward_session_single(
        self,
        batch: dict[str, Tensor],
        state: dict[str, object] | None = None,
        *,
        enable_early_exit: bool | None = None,
        v15_coupling: Any | None = None,
        v15_context: Any | None = None,
        v15_unified_horizon_head: nn.Module | None = None,
        v15_factor_bridge: Any | None = None,
        v15_factors: Tensor | None = None,
        v15_factor_mask: Tensor | None = None,
        fm8_active_mask: Tensor | None = None,
        fm8_ids_for_submodules: Tensor | None = None,
        fm8_ids_for_v15: Tensor | None = None,
        update_persistent_buffers: bool = True,
        _post_update_sink: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Strictly causal single-session forward pass across all 5 pillars (0 syncs)."""
        prices_raw = batch["prices"]
        v15_active = False
        v15_bridge_active = False
        v15_ctx_eff = v15_context
        if (
            v15_coupling is not None
            or v15_factor_bridge is not None
            or v15_unified_horizon_head is not None
        ):
            from mars_titan.v15.tier_b.intra_family_deep_coupling import (
                assert_v15_strict_fp32_runtime,
                extract_v15_fm8_partition_ids,
                is_v15_coupling_active,
                is_v15_factor_bridge_active,
                with_v15_context_fm8,
            )

            v15_active = is_v15_coupling_active(v15_coupling, v15_context)
            v15_bridge_active = is_v15_factor_bridge_active(v15_factor_bridge, v15_factors)
            if v15_active or v15_bridge_active or v15_unified_horizon_head is not None:
                assert_v15_strict_fp32_runtime(prices_raw, v15_factors, module=self, batch=batch)
            if v15_active or v15_bridge_active:
                if fm8_ids_for_v15 is not None:
                    if (
                        v15_context is not None
                        and is_dataclass(v15_context)
                        and not isinstance(v15_context, type)
                    ):
                        v15_ctx_eff = replace(v15_context, fm8_partition_id=fm8_ids_for_v15)
                    else:
                        v15_ctx_eff = with_v15_context_fm8(v15_context, fm8_ids_for_v15)
                else:
                    _fm8 = extract_v15_fm8_partition_ids(v15_context, batch)
                    if _fm8 is not None:
                        v15_ctx_eff = with_v15_context_fm8(v15_context, _fm8)
        n_assets = int(prices_raw.shape[0])
        device, dtype = prices_raw.device, prices_raw.dtype

        if n_assets == 0:
            if v15_active or v15_bridge_active:
                core_empty = self.core.forward_session(
                    batch,
                    state=state,
                    enable_early_exit=enable_early_exit,
                    v15_coupling=v15_coupling if v15_active else None,
                    v15_context=v15_ctx_eff if (v15_active or v15_bridge_active) else None,
                    v15_factor_bridge=v15_factor_bridge if v15_bridge_active else None,
                    v15_factors=v15_factors if v15_bridge_active else None,
                    v15_factor_mask=v15_factor_mask if v15_bridge_active else None,
                )
            else:
                core_empty = self.core.forward_session(
                    batch, state=state, enable_early_exit=enable_early_exit
                )
            z0 = torch.zeros((), device=device, dtype=dtype)
            core_empty["router_z_loss"] = z0
            core_empty["f5_ortho_loss"] = z0
            if self.f5_head.holonic_tower is not None:
                core_empty["holonic_loss"] = z0
            if self.arsenal32 is not None:
                core_empty["arsenal32_router_z_loss"] = z0
            if self.extreme_vib is not None:
                core_empty["extreme_noise_aux_loss"] = z0
                core_empty["p_noise"] = torch.zeros(0, device=device, dtype=dtype)
                core_empty["noise_zone_logits"] = torch.zeros(0, device=device, dtype=dtype)
                core_empty["z_noise_energy"] = torch.zeros(0, device=device, dtype=dtype)
            if self.regime_ttc_gate is not None:
                core_empty["regime_ttc_gate"] = torch.full((), 0.5, device=device, dtype=dtype)
            core_empty["epistemic_logvar"] = torch.zeros(
                (0, len(self.config.horizons)), device=device, dtype=dtype
            )
            if v15_unified_horizon_head is not None:
                ho_empty = v15_unified_horizon_head(core_empty["final_hidden"])
                core_empty["v15_horizon_output"] = ho_empty
                core_empty["quantiles"] = ho_empty.quantiles_log.to(dtype=dtype)
                if v15_active and v15_coupling._hook_active(
                    "compute_end_to_end_decision_head",
                    enabled=True,
                    context_enabled=getattr(v15_ctx_eff, "enabled", None),
                ):
                    dec_empty = v15_coupling.compute_end_to_end_decision_head(
                        core_empty["final_hidden"],
                        horizon_output=ho_empty,
                        horizon_idx=getattr(v15_ctx_eff, "horizon_idx", None),
                        w_prev=getattr(v15_ctx_eff, "w_prev", None),
                        adv_ctx=getattr(v15_ctx_eff, "adv_ctx", None),
                        killswitch_signal=getattr(v15_ctx_eff, "killswitch_signal", None),
                        as_of_ts_ns=getattr(v15_ctx_eff, "as_of_ts_ns", None),
                        realized_returns=getattr(v15_ctx_eff, "realized_returns", None),
                        factor_loadings=getattr(v15_ctx_eff, "factor_loadings", None),
                        tradable_mask=getattr(v15_ctx_eff, "tradable_mask", None),
                        market_ids=getattr(v15_ctx_eff, "market_ids", None),
                        instrument_types=getattr(v15_ctx_eff, "instrument_types", None),
                        fm8_partition_id=getattr(v15_ctx_eff, "fm8_partition_id", None),
                        partition_gross_budgets=getattr(
                            v15_ctx_eff, "partition_gross_budgets", None
                        ),
                        enabled=True,
                    )
                    v15_d_empty = dict(core_empty.get("v15_coupling") or {})
                    v15_d_empty["decision"] = dec_empty
                    core_empty["v15_coupling"] = v15_d_empty
            return core_empty

        # Prepare strictly causal context/exposures/rmt for SigmoidLossFreeFactorMoE trunk
        raw_ctx = batch.get("high_snr_context", batch.get("context"))
        if isinstance(raw_ctx, Tensor) and int(raw_ctx.shape[0]) == n_assets:
            ctx_t = _sanitize(raw_ctx.to(device=device, dtype=dtype), clip=8.0)
        else:
            ctx_t = torch.zeros((n_assets, self.config.context_dim), device=device, dtype=dtype)
        raw_exp = batch.get("exposures")
        exp_t = (
            _sanitize(raw_exp.to(device=device, dtype=dtype), clip=20.0)
            if isinstance(raw_exp, Tensor) and int(raw_exp.shape[0]) == n_assets
            else None
        )
        raw_rmt = batch.get("rmt_loadings")
        rmt_t = (
            _sanitize(raw_rmt.to(device=device, dtype=dtype), clip=20.0)
            if isinstance(raw_rmt, Tensor) and int(raw_rmt.shape[0]) == n_assets
            else None
        )

        # Shadow diff_xasset_attn.landmarks with Newton-Schulz polar-orthogonalized basis
        # (works seamlessly with Google DCA `_run_xasset_attn_qkv` per #483 P0-1!)
        f5_ortho_loss = torch.zeros((), device=device, dtype=dtype)
        xattn = self.core.diff_xasset_attn
        orig_landmarks = None
        if (
            self.ortho_factor_basis is not None
            and xattn is not None
            and hasattr(xattn, "landmarks")
        ):
            orig_landmarks = xattn._parameters["landmarks"]
            if orig_landmarks is None:
                raise RuntimeError("Invariant violation: xattn._parameters['landmarks'] is None")
            q_eff, o_diag = self.ortho_factor_basis(orig_landmarks)
            f5_ortho_loss = o_diag["ortho_reg_loss"].to(dtype=dtype)
            xattn._parameters["landmarks"] = q_eff  # type: ignore[assignment]

        # Snapshot previous-session tool weights & IDs BEFORE `self.core.forward_session`
        # overwrites `st["last_tool_w_prev"]` with current-session tool weights!
        prev_tool_w_before_core = state.get("last_tool_w_prev") if isinstance(state, dict) else None
        prev_tool_ids_before_core = (
            (
                state.get("last_f5_prev_asset_ids")
                if isinstance(state.get("last_f5_prev_asset_ids"), Tensor)
                else state.get("last_tool_w_prev_ids")
            )
            if isinstance(state, dict)
            else None
        )
        raw_mm = batch.get("modality_mask")
        if not isinstance(raw_mm, Tensor):
            raw_mm = batch.get("modality_present")
        mm_arg = raw_mm if isinstance(raw_mm, Tensor) else None
        with (
            self.moe_trunk.step_scope(
                ctx_t, exp_t, rmt_t, update_buffers=update_persistent_buffers
            ) as moe_scope,
            self.f5_head.step_scope(mm_arg, update_buffers=update_persistent_buffers) as head_scope,
        ):
            try:
                if v15_active or v15_bridge_active:
                    out = self.core.forward_session(
                        batch,
                        state=state,
                        enable_early_exit=enable_early_exit,
                        v15_coupling=v15_coupling if v15_active else None,
                        v15_context=v15_ctx_eff if (v15_active or v15_bridge_active) else None,
                        v15_factor_bridge=v15_factor_bridge if v15_bridge_active else None,
                        v15_factors=v15_factors if v15_bridge_active else None,
                        v15_factor_mask=v15_factor_mask if v15_bridge_active else None,
                    )
                else:
                    out = self.core.forward_session(
                        batch, state=state, enable_early_exit=enable_early_exit
                    )
            finally:
                if orig_landmarks is not None and xattn is not None:
                    xattn._parameters["landmarks"] = orig_landmarks
                z_losses = list(moe_scope["z_losses"])
                load_ratios = list(moe_scope["load_ratios"])
                expert_loads = list(moe_scope["expert_loads"])
                hol_diags = list(head_scope["holonic_diags"])
                coh = head_scope["last_coherence"][-1] if head_scope["last_coherence"] else None
        if _post_update_sink is not None and expert_loads:
            _post_update_sink["moe_expert_loads"] = torch.stack(expert_loads).mean(dim=0)

        router_z_loss = (
            torch.stack(z_losses).mean().to(dtype=dtype)
            if z_losses
            else torch.zeros((), device=device, dtype=dtype)
        )
        out["router_z_loss"] = router_z_loss
        out["f5_ortho_loss"] = f5_ortho_loss
        if load_ratios:
            out["moe_load_max_min_ratio"] = torch.stack(load_ratios).mean()
        if coh is not None:
            out["f5_phase_coherence"] = coh
        if hol_diags:
            last_hd = hol_diags[-1]
            out["holonic_loss"] = (
                torch.stack([hd["holonic_loss"] for hd in hol_diags]).mean().to(dtype=dtype)
            )
            out["holonic_r_scale0"] = last_hd["r_scale0_cell"]
            out["holonic_r_scale1"] = last_hd["r_scale1_asset"]
            out["holonic_r_scale2"] = last_hd["r_scale2_galaxy"]
            out["holonic_r_scale3_hemi"] = last_hd["r_scale3_hemi"]
            out["holonic_r_scale3_universe"] = last_hd["r_scale3_universe"]
            out["holonic_panic_brake"] = last_hd["g_panic_brake_mean"]
            out["holonic_galaxy_entropy_ratio"] = last_hd["galaxy_entropy_ratio"]

        # Pillar 3: Agentic Tool Consensus (strictly AFTER DCA+mHC loops -> 0 double-routing!)
        loop_outs: list[dict[str, Tensor]] = list(out["loop_outputs"])  # type: ignore[arg-type]
        st: dict[str, Any] = dict(out["state"])  # type: ignore[arg-type]
        curr_aids = batch.get("asset_ids")
        prev_saved_ids = st.get("last_f5_prev_asset_ids")

        _int_dtypes = (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8)
        curr_aids_valid = (
            isinstance(curr_aids, Tensor)
            and curr_aids.ndim == 1
            and curr_aids.dtype in _int_dtypes
            and int(curr_aids.shape[0]) >= n_assets
        )

        def _align_prev_by_ids(prev_val: object, prev_ids: object, target_n: int) -> Tensor | None:
            if not isinstance(prev_val, Tensor) or target_n < 0:
                return None
            # Strict integral-ID alignment (0 host syncs, rejects float aliasing & bad lengths!)
            if (
                curr_aids_valid
                and isinstance(curr_aids, Tensor)
                and isinstance(prev_ids, Tensor)
                and prev_ids.ndim == 1
                and prev_ids.dtype in _int_dtypes
                and int(prev_ids.shape[0]) == int(prev_val.shape[0])
                and int(curr_aids.shape[0]) >= target_n
            ):
                p_ids = prev_ids.detach().to(device=prev_val.device, dtype=torch.int64)
                c_ids = curr_aids[:target_n].detach().to(device=prev_val.device, dtype=torch.int64)
                aligned = torch.zeros(
                    (target_n, *prev_val.shape[1:]),
                    device=prev_val.device,
                    dtype=prev_val.dtype,
                )
                n_p = int(p_ids.shape[0])
                if n_p > 0 and target_n > 0:
                    order_p = torch.argsort(p_ids, stable=True)
                    p_sorted = p_ids[order_p]
                    pos = (torch.searchsorted(p_sorted, c_ids, right=True) - 1).clamp(0, n_p - 1)
                    matched = p_sorted[pos] == c_ids
                    src_idx = order_p[pos]
                    m_view = matched.view((target_n,) + (1,) * (prev_val.ndim - 1))
                    aligned = torch.where(m_view, prev_val[src_idx], aligned)
                return aligned
            if isinstance(prev_ids, Tensor) or curr_aids_valid:
                # Asset IDs exist on one side or are malformed -> never silently mismatch row order!
                return None
            return prev_val if int(prev_val.shape[0]) == target_n else None

        w_prev_in = batch.get("w_prev")
        if w_prev_in is None:
            w_prev_in = _align_prev_by_ids(
                prev_tool_w_before_core, prev_tool_ids_before_core, n_assets
            )
        adv_in = batch.get("adv_usd")
        if adv_in is None and isinstance(batch.get("liquidity_weights"), Tensor):
            lw = _sanitize(batch["liquidity_weights"].to(device=device, dtype=dtype)).clamp(
                0.05, 5.0
            )
            adv_in = lw * 1e7

        tool_ep_delta: Tensor | None = None
        tool_rel: Tensor | None = None
        if self.agentic_tools is not None:
            loop_a0 = torch.stack([s["alpha"][:, 0] for s in loop_outs], dim=-1)
            ag_out = self.agentic_tools(
                h_core=out["final_hidden"],  # type: ignore[arg-type]
                loop_alphas=loop_a0,
                vol_pred=out["vol_pred"],  # type: ignore[arg-type]
                epist_err=out["epistemic_error"],  # type: ignore[arg-type]
                ctx=ctx_t,
                w_prev=w_prev_in if isinstance(w_prev_in, Tensor) else None,
                adv_usd=adv_in if isinstance(adv_in, Tensor) else None,
                mod_mask=batch.get("modality_mask"),
                mod_age=batch.get("modality_age"),
                update_tool_buffers=bool(self.training and update_persistent_buffers),
                fm8_partition_ids=fm8_ids_for_submodules,
                active_mask=fm8_active_mask if fm8_ids_for_submodules is None else None,
            )
            if _post_update_sink is not None:
                t4_d = ag_out.get("t_out", {}).get("t4", {})
                if isinstance(t4_d, dict) and isinstance(t4_d.get("active_mod_frac"), Tensor):
                    _post_update_sink["active_mod_frac"] = t4_d["active_mod_frac"].detach()
            # Enrich final loop output with agentic residual refinement BEFORE simplex fusion
            last_l = dict(loop_outs[-1])
            last_l["alpha"] = last_l["alpha"] + ag_out["delta_alpha"]
            last_l["pred_return"] = last_l["factor_return"] + last_l["alpha"]
            loop_outs = [*loop_outs[:-1], last_l]

            tool_ep_delta = ag_out["epistemic_logvar_delta"]
            tool_rel = ag_out["t_out"]["t4"]["asset_mod_reliability"].squeeze(0)
            out["final_hidden"] = ag_out["h_agentic"]
            out["f5_tool_router_weights"] = ag_out["router_weights"]
            out["f5_tool_global_vec"] = ag_out["tool_global_vec"]
            out["f5_tool_epistemic_var"] = ag_out["tool_epistemic_var"]
            st["last_f5_spec_alphas"] = ag_out["spec_alphas"].detach()

        if self.arsenal32 is not None:
            pa_prev = _align_prev_by_ids(
                st.get("last_f5_arsenal32_prev_alpha"), prev_saved_ids, n_assets
            )
            ars_kw: dict[str, Any] = {"v15_coupling_enabled": True} if v15_active else {}
            ars_out = self.arsenal32(
                out["final_hidden"],  # type: ignore[arg-type]
                batch=batch,
                context=ctx_t,
                prev_alpha=pa_prev if isinstance(pa_prev, Tensor) else None,
                update_balance_bias=bool(self.training and update_persistent_buffers),
                update_domain_inertia=bool(update_persistent_buffers),
                **ars_kw,
            )
            last_l = dict(loop_outs[-1])
            last_l["alpha"] = last_l["alpha"] + ars_out["delta_alpha"]
            last_l["pred_return"] = last_l["factor_return"] + last_l["alpha"]
            loop_outs = [*loop_outs[:-1], last_l]

            ars_ep = ars_out["epistemic_logvar_delta"]
            tool_ep_delta = ars_ep if tool_ep_delta is None else (tool_ep_delta + 0.5 * ars_ep)
            out["final_hidden"] = ars_out["h_arsenal"]
            out["arsenal32_router_z_loss"] = ars_out["router_z_loss"]
            out["arsenal32_active_tools_eff"] = ars_out["active_tools_eff"]
            out["arsenal32_domain_weights"] = ars_out["domain_weights"]
            out["arsenal32_tool_weights"] = ars_out["tool_weights"]
            st["last_f5_arsenal32_spec_alphas"] = ars_out["spec_alphas"].detach()

        # Wave-7A Opt-In Extreme Signal-vs-Noise Disentanglement (no-op when flag=False!)
        if self.extreme_sv_shrinkage is not None and self.extreme_vib is not None:
            h_sv, sv_diag = self.extreme_sv_shrinkage(out["final_hidden"])  # type: ignore[arg-type]
            prev_a_use = _align_prev_by_ids(
                st.get("last_f5_extreme_prev_alpha"), prev_saved_ids, n_assets
            )
            vib_out = self.extreme_vib(
                h_sv,
                alpha_pred=loop_outs[-1]["alpha"][:, 0],
                realized_vol=out["vol_pred"][:, 0],  # type: ignore[index]
                adv_usd=adv_in if isinstance(adv_in, Tensor) else None,
                prev_alpha=prev_a_use,
                modality_mask=raw_mm if isinstance(raw_mm, Tensor) else None,
                modality_age=batch.get("modality_age"),
            )
            last_l = dict(loop_outs[-1])
            last_l["alpha"] = last_l["alpha"] + vib_out["sig_alpha_delta"]
            last_l["pred_return"] = last_l["factor_return"] + last_l["alpha"]
            loop_outs = [*loop_outs[:-1], last_l]

            out["final_hidden"] = vib_out["h_clean"]
            out["extreme_noise_aux_loss"] = vib_out["vib_aux_loss"]
            out["z_noise_energy"] = vib_out["z_noise_energy"]
            out["sv_spectral_snr"] = sv_diag["spectral_snr"]
            out["sv_n_signal_modes"] = sv_diag["n_signal_modes_soft"]
            out["sv_bulk_attenuated_frac"] = sv_diag["bulk_energy_attenuated_frac"]
            if self.noise_deadzone_loss is not None:
                nz_out = self.noise_deadzone_loss.predict_noise_prob(
                    h=vib_out["h_clean"],
                    alpha_pred=last_l["alpha"][:, 0].detach(),
                    realized_vol=out["vol_pred"][:, 0],  # type: ignore[index]
                    adv_usd=adv_in if isinstance(adv_in, Tensor) else None,
                    z_noise_energy=vib_out["z_noise_energy"],
                    modality_present=raw_mm if isinstance(raw_mm, Tensor) else None,
                )
                out["p_noise"] = nz_out["p_noise"]
                out["noise_zone_logits"] = nz_out["noise_logits"]
                out["extreme_noise_market"] = self.config.market

        # Pillar 4a: EpistemicLoopSimplex fusion across K tied loops
        blended, s_diag = self.loop_simplex(loop_outs, context=ctx_t)
        alpha_cur = blended["alpha"]
        ep_logvar = blended["epistemic_logvar"]
        ep_err = blended["epistemic_error"]

        if tool_ep_delta is not None:
            d_t = tool_ep_delta.to(device=device, dtype=ep_logvar.dtype).unsqueeze(-1)
            ep_logvar = (ep_logvar + d_t).clamp(-8.0, 4.0)
            ep_err = (ep_err * torch.exp(0.5 * d_t.clamp(-4.0, 4.0))).clamp(1e-5, 2.0)

        # Pillar 4b: Genuine Causal Best-of-S (S=5) Test-Time Computing Verification & Re-Ranking
        if self.ttc_verifier is not None:
            ttc_out = self.ttc_verifier(
                alpha_base=alpha_cur,
                vol_pred=blended["vol_pred"],
                epist_err=ep_err,
                exposures=exp_t,
                w_prev=w_prev_in if isinstance(w_prev_in, Tensor) else None,
                adv_usd=adv_in if isinstance(adv_in, Tensor) else None,
                tool_reliability=tool_rel,
                valid_mask=fm8_active_mask,
            )
            d_ttc = (
                ttc_out["ttc_epistemic_delta"]
                .to(device=device, dtype=ep_logvar.dtype)
                .unsqueeze(-1)
            )
            if self.regime_ttc_gate is not None:
                gate_out = self.regime_ttc_gate(
                    alpha_base=alpha_cur,
                    alpha_ttc=ttc_out["alpha_ttc"],
                    epist_err=ep_err,
                    vol_pred=blended["vol_pred"],
                    ttc_epistemic_delta=d_ttc,
                    ttc_epistemic_var=ttc_out["ttc_epistemic_var"],
                    spectral_snr=out.get("sv_spectral_snr"),
                    z_noise_energy=out.get("z_noise_energy"),
                    p_noise=out.get("p_noise"),
                    modality_mask=raw_mm if isinstance(raw_mm, Tensor) else None,
                    modality_age=batch.get("modality_age"),
                    update_ema=bool(self.training and update_persistent_buffers),
                )
                alpha_cur = gate_out["alpha_gated"]
                d_ttc = gate_out["ttc_epistemic_delta_gated"]
                out["regime_ttc_gate"] = gate_out["ttc_gate"]
                out["regime_ttc_snr"] = gate_out["session_snr"]
                out["regime_ttc_entropy"] = gate_out["noise_entropy"]
            else:
                alpha_cur = ttc_out["alpha_ttc"]
            ep_logvar = (ep_logvar + d_ttc).clamp(-8.0, 4.0)
            ep_err = (ep_err * torch.exp(0.5 * d_ttc.clamp(-4.0, 4.0))).clamp(1e-5, 2.0)
            out["ttc_candidate_weights"] = ttc_out["ttc_candidate_weights"]
            out["ttc_candidate_scores"] = ttc_out["ttc_candidate_scores"]
            out["ttc_best_idx"] = ttc_out["ttc_best_idx"]
            out["ttc_stress_improvement"] = ttc_out["ttc_stress_improvement"]
            out["ttc_epistemic_var"] = ttc_out["ttc_epistemic_var"]

        # Propagate final verified predictions to BOTH top-level `out` AND `loop_outputs[-1]`
        # so MMARRSMultiTaskLoss & TailMonotonicRankLoss train 100% of F5 parameters!
        pred_ret_final = blended["factor_return"] + alpha_cur
        final_loop = dict(loop_outs[-1])
        final_loop["alpha"] = alpha_cur
        final_loop["pred_return"] = pred_ret_final
        final_loop["quantiles"] = blended["quantiles"]
        final_loop["vol_pred"] = blended["vol_pred"]
        final_loop["epistemic_logvar"] = ep_logvar
        final_loop["epistemic_error"] = ep_err

        out["alpha"] = alpha_cur
        out["pred_return"] = pred_ret_final
        out["quantiles"] = blended["quantiles"]
        out["vol_pred"] = blended["vol_pred"]
        out["epistemic_logvar"] = ep_logvar
        out["epistemic_error"] = ep_err
        if "tabm_mini_members" in final_loop:
            out["tabm_mini_members"] = final_loop["tabm_mini_members"]
        if "tabm_epistemic_std" in final_loop:
            out["tabm_epistemic_std"] = final_loop["tabm_epistemic_std"]
        out["loop_outputs"] = [*loop_outs[:-1], final_loop]
        out["loop_simplex_weights"] = s_diag["loop_simplex_weights"]
        out["loop_expected_depth"] = s_diag["loop_expected_depth"]
        out["loop_epistemic_var"] = s_diag["loop_epistemic_var"]
        st["last_tool_w_prev"] = (
            CausalBestOfSTTCVerifier._weights_from_alpha(alpha_cur[:, 0].unsqueeze(0))
            .squeeze(0)
            .detach()
        )
        if self.arsenal32 is not None:
            st["last_f5_arsenal32_prev_alpha"] = alpha_cur[:, 0].detach()
        if self.extreme_vib is not None:
            st["last_f5_extreme_prev_alpha"] = alpha_cur[:, 0].detach()
        if curr_aids_valid and isinstance(curr_aids, Tensor):
            st["last_f5_prev_asset_ids"] = curr_aids[:n_assets].detach()
        else:
            st.pop("last_f5_prev_asset_ids", None)
        out["state"] = st

        # [ROI #1] Opt-in UnifiedHorizonHead (10/12H x 19Q + ruin) + H_O2O decision bridge
        if v15_unified_horizon_head is not None:
            h_for_head: Tensor = out["final_hidden"]  # type: ignore[assignment]
            ho = v15_unified_horizon_head(h_for_head)
            out["v15_horizon_output"] = ho
            out["quantiles"] = ho.quantiles_log.to(dtype=dtype)
            if v15_active and v15_coupling._hook_active(
                "compute_end_to_end_decision_head",
                enabled=True,
                context_enabled=getattr(v15_ctx_eff, "enabled", None),
            ):
                dec_out = v15_coupling.compute_end_to_end_decision_head(
                    h_for_head,
                    horizon_output=ho,
                    horizon_idx=getattr(v15_ctx_eff, "horizon_idx", None),
                    w_prev=getattr(v15_ctx_eff, "w_prev", None),
                    adv_ctx=getattr(v15_ctx_eff, "adv_ctx", None),
                    killswitch_signal=getattr(v15_ctx_eff, "killswitch_signal", None),
                    as_of_ts_ns=getattr(v15_ctx_eff, "as_of_ts_ns", None),
                    realized_returns=getattr(v15_ctx_eff, "realized_returns", None),
                    factor_loadings=getattr(v15_ctx_eff, "factor_loadings", None),
                    tradable_mask=getattr(v15_ctx_eff, "tradable_mask", None),
                    market_ids=getattr(v15_ctx_eff, "market_ids", None),
                    instrument_types=getattr(v15_ctx_eff, "instrument_types", None),
                    fm8_partition_id=getattr(v15_ctx_eff, "fm8_partition_id", None),
                    partition_gross_budgets=getattr(v15_ctx_eff, "partition_gross_budgets", None),
                    enabled=True,
                )
                v15_d = dict(out.get("v15_coupling") or {})
                v15_d["decision"] = dec_out
                out["v15_coupling"] = v15_d
        if v15_active or v15_bridge_active or v15_unified_horizon_head is not None:
            from mars_titan.v15.tier_b.intra_family_deep_coupling import (
                attach_v15_strict_fp32_backward_guard,
            )

            for _gk in ("alpha", "pred_return", "quantiles", "final_hidden"):
                _gv = out.get(_gk)
                if isinstance(_gv, Tensor) and _gv.is_floating_point() and _gv.requires_grad:
                    out[_gk] = attach_v15_strict_fp32_backward_guard(_gv)
        return out

    def forward(
        self,
        batch: dict[str, Tensor],
        state: dict[str, object] | None = None,
        *,
        enable_early_exit: bool | None = None,
        v15_coupling: Any | None = None,
        v15_context: Any | None = None,
        v15_unified_horizon_head: nn.Module | None = None,
        v15_factor_bridge: Any | None = None,
        v15_factors: Tensor | None = None,
        v15_factor_mask: Tensor | None = None,
    ) -> dict[str, Any]:
        if (
            v15_coupling is None
            and v15_context is None
            and v15_unified_horizon_head is None
            and v15_factor_bridge is None
            and v15_factors is None
            and v15_factor_mask is None
        ):
            return self.forward_session(batch, state=state, enable_early_exit=enable_early_exit)
        return self.forward_session(
            batch,
            state=state,
            enable_early_exit=enable_early_exit,
            v15_coupling=v15_coupling,
            v15_context=v15_context,
            v15_unified_horizon_head=v15_unified_horizon_head,
            v15_factor_bridge=v15_factor_bridge,
            v15_factors=v15_factors,
            v15_factor_mask=v15_factor_mask,
        )

    def step_matured(
        self,
        state: dict[str, object] | None,
        *,
        matured_batch: dict[str, Tensor] | None = None,
        matured_targets: Tensor,
        matured_preds: Tensor | None = None,
        matured_ach: Tensor | None = None,
        matured_ne: Tensor | None = None,
        asset_ids: Tensor | None = None,
        keep_grad: bool = False,
        v15_coupling: Any | None = None,
        v15_context: Any | None = None,
        adv_std_floor: float = 0.005,
        matured_at_ts_ns: int | None = None,
        decision_ts_ns: int | None = None,
        is_oof: bool | None = None,
        require_matured: bool | None = None,
    ) -> dict[str, object]:
        """Strictly causal `< t` matured memory + online GRPO-LOTO update (works in train & eval!).

        In `eval()`, `keep_grad` is forced False and `GRPO-LOTO` prior mutation is a strict no-op,
        while the 3-Memory bank performs genuine causal test-time adaptation strictly from `< t`!
        OOF & `< t` maturity causality validation runs atomically at entry BEFORE
        `self.core.step_matured`.
        """
        v15_active = False
        if v15_coupling is not None:
            from mars_titan.v15.tier_b.intra_family_deep_coupling import (
                assert_v15_strict_fp32_runtime,
                is_v15_coupling_active,
            )

            v15_active = is_v15_coupling_active(v15_coupling, v15_context)
            if v15_active:
                assert_v15_strict_fp32_runtime(
                    matured_targets, matured_preds, module=self, batch=matured_batch
                )
        eff_require_matured = bool(v15_active) if require_matured is None else bool(require_matured)
        if (
            v15_active
            or eff_require_matured
            or is_oof is not None
            or matured_at_ts_ns is not None
            or decision_ts_ns is not None
            or adv_std_floor != 0.005
            or isinstance(adv_std_floor, bool)
        ):
            from mars_titan.v15.tier_b.intra_family_deep_coupling import (
                validate_v15_dr_grpo_oof_and_maturity,
            )

            validate_v15_dr_grpo_oof_and_maturity(
                is_oof=True if is_oof is None else is_oof,  # type: ignore[arg-type]
                matured_at_ts_ns=matured_at_ts_ns,
                decision_ts_ns=decision_ts_ns,
                require_matured=eff_require_matured,
                adv_std_floor=adv_std_floor,
            )
        st_next = self.core.step_matured(
            state,
            matured_batch=matured_batch,
            matured_targets=matured_targets,
            matured_preds=matured_preds,
            matured_ach=matured_ach,
            matured_ne=matured_ne,
            asset_ids=asset_ids,
            keep_grad=bool(keep_grad and self.training),
            v15_coupling=v15_coupling,
            v15_context=v15_context,
        )
        if (
            self.training
            and self.agentic_tools is not None
            and isinstance(state, dict)
            and isinstance(state.get("last_f5_spec_alphas"), Tensor)
        ):
            y_1d = (
                matured_targets[:, 0] if matured_targets.ndim >= 2 else matured_targets.reshape(-1)
            )
            self.agentic_tools.update_grpo_loto_prior(
                state["last_f5_spec_alphas"],  # type: ignore[arg-type]
                y_1d,
                adv_std_floor=adv_std_floor,
                matured_at_ts_ns=matured_at_ts_ns,
                decision_ts_ns=decision_ts_ns,
                is_oof=is_oof,
                require_matured=eff_require_matured,
            )
        if (
            self.training
            and self.arsenal32 is not None
            and isinstance(state, dict)
            and isinstance(state.get("last_f5_arsenal32_spec_alphas"), Tensor)
        ):
            y_1d = (
                matured_targets[:, 0] if matured_targets.ndim >= 2 else matured_targets.reshape(-1)
            )
            self.arsenal32.update_grpo_loto_prior(
                state["last_f5_arsenal32_spec_alphas"],  # type: ignore[arg-type]
                y_1d,
                adv_std_floor=adv_std_floor,
                matured_at_ts_ns=matured_at_ts_ns,
                decision_ts_ns=decision_ts_ns,
                is_oof=is_oof,
                require_matured=eff_require_matured,
            )
        return st_next


def build_mars_titan_f5_apex_agentic(
    variant: str | MarsTitanF5Config = "F5_apex_agentic",
    *,
    market: Literal["US", "CN", "CRYPTO"] | None = None,
    seed: int | None = None,
    **overrides: Any,
) -> MarsTitanF5ApexAgentic:
    """Factory building Official Family 5 (`F5_mars_titan_apex_agentic`) or its ablations."""

    def _construct() -> MarsTitanF5ApexAgentic:
        if isinstance(variant, MarsTitanF5Config):
            if market is None and not overrides:
                return MarsTitanF5ApexAgentic(variant)
            kw = asdict(variant)
            if market is not None:
                kw["market"] = market
            kw.update(overrides)
            return MarsTitanF5ApexAgentic(MarsTitanF5Config(**kw))

        v_key = str(variant)
        if v_key not in F5_VARIANTS:
            raise ValueError(f"Unknown F5 variant {v_key!r}; valid: {sorted(F5_VARIANTS)}")
        spec = {k: v for k, v in F5_VARIANTS[v_key].items() if k != "description"}
        spec["variant"] = v_key
        if market is not None:
            spec["market"] = market
        spec.update(overrides)
        return MarsTitanF5ApexAgentic(MarsTitanF5Config(**spec))

    if seed is not None:
        with torch.random.fork_rng(enabled=True):
            torch.manual_seed(int(seed))
            return _construct()
    return _construct()


def build_f5_mup_optimizer(
    model: MarsTitanF5ApexAgentic,
    *,
    base_lr: float = 1e-3,
    weight_decay: float = 1e-2,
    base_width: int = 128,
    use_cautious: bool = True,
    use_orthograd: bool = True,
) -> CautiousOrthoGradOptimizerWrapper:
    """Build `from_mup` `CautiousOrthoGradOptimizerWrapper` (`betas=(0.9,0.95), eps=1e-10`)."""
    return CautiousOrthoGradOptimizerWrapper.from_mup(
        model,
        base_lr=base_lr,
        weight_decay=weight_decay,
        width=int(model.config.hidden_dim),
        base_width=base_width,
        use_cautious=use_cautious,
        use_orthograd=use_orthograd,
    )


def compute_f5_composite_loss(
    out: dict[str, Any],
    targets: dict[str, Tensor],
    *,
    multitask_loss: MMARRSMultiTaskLoss | None = None,
    tail_rank_loss: TailMonotonicRankLoss | None = None,
    prev_pred: Tensor | None = None,
    exposures: Tensor | None = None,
    horizon_mask: Tensor | None = None,
    w_tail_rank: float = 0.35,
    w_router_z: float = 1.0,
    w_ortho: float = 0.05,
    w_mem_ortho: float = 0.02,
    w_tool_aux: float = 0.05,
    w_cm_align: float = 0.05,
    w_holonic: float = 0.05,
    w_extreme_noise: float = 0.15,
    w_deadzone_loss: float = 0.20,
) -> dict[str, Tensor]:
    """Unified F5 composite loss combining MMARRSMultiTaskLoss + TailMonotonicRankLoss + aux."""
    mt_fn = multitask_loss or MMARRSMultiTaskLoss(use_fused_blackwell_kernels=False)
    tr_fn = tail_rank_loss or TailMonotonicRankLoss()

    mt = mt_fn(
        step_outputs=out["loop_outputs"],
        targets=targets,
        exposures=exposures,
        horizon_mask=horizon_mask,
    )
    tr = tr_fn(
        out["alpha"],
        targets["returns"],
        epistemic_logvar=out.get("epistemic_logvar"),
        prev_pred=prev_pred,
    )
    total = mt["total"] + float(w_tail_rank) * tr["total"]
    for key, weight in (
        ("router_z_loss", w_router_z),
        ("arsenal32_router_z_loss", w_router_z),
        ("f5_ortho_loss", w_ortho),
        ("mem_ortho_loss", w_mem_ortho),
        ("tool_aux_loss", w_tool_aux),
        ("cm_align_loss", w_cm_align),
        ("holonic_loss", w_holonic),
        ("extreme_noise_aux_loss", w_extreme_noise),
    ):
        aux_t = out.get(key)
        if isinstance(aux_t, Tensor) and float(weight) > 0.0:
            total = total + float(weight) * aux_t

    nz_logits = out.get("noise_zone_logits")
    if isinstance(nz_logits, Tensor) and float(w_deadzone_loss) > 0.0:
        dz_mkt: Literal["US", "CN"] = (
            "CN" if str(out.get("extreme_noise_market", "US")).upper() == "CN" else "US"
        )
        dz_terms = compute_dual_polarity_deadzone_terms(
            out["alpha"],
            targets["returns"],
            market=dz_mkt,
            realized_vol=out.get("vol_pred"),
            noise_logits=nz_logits,
            p_noise=out.get("p_noise"),
        )
        total = total + float(w_deadzone_loss) * dz_terms["total"]

    return dict(
        total=total,
        multitask=mt["total"],
        tail_rank=tr["total"],
        loss_epistemic_nll=tr["loss_epistemic_nll"],
        loss_quintile_mono=tr["loss_quintile_mono"],
    )

"""Frontier Extreme-Quality Multimodal Fusion & Cross-Modal Interaction (`MARS-TITAN`).

Institutional-grade, zero-host-sync (`audit_zero_host_syncs == 0`), zero-runtime-`torch.tensor()`,
master-precision FP32/FP64 under BF16 autocast multimodal architecture spanning ALL 5 canonical
modalities (`prices`, `fundamentals`, `macro`, `news`, `charts`) across ALL 4 independent
MARS-TITAN families (`F1 t15b_full_v2`, `F2 nb_v2_fhrr_lgn_pi`, `F3 v14c_tied_xasset_cf`,
`F4 cog_v2_10tools_soft_k3`) AND Crown-Jewel 3-Memory Causal MARS-TITAN v4 (`M5`/`M7`):

  1. **`ContinuousStalenessKernel` & `ContinuousStalenessModalityEncoder`**:
     - Learnable multi-timescale continuous exponential decay basis
       `phi_{m,k}(age_m) = exp(-lambda_{m,k} * log(1 + age_m))` with domain-calibrated initial
       half-lives per modality (News decays rapidly over hours/days; Fundamentals decay slowly
       over weeks/quarters; Prices & Charts react immediately) and a provably strictly monotonic
       convex freshness summary `f_m(age_m) in (0, 1]`.
     - Wraps `ObservedSlotEncoder` (from `frontier_modules_sota.py`) to preserve exact
       pre-imputation slot masks (`fundamentals_obs_mask`, `macro_obs_mask`, or packed
       `encoded_v31_78` / `encoded_v31_420` triplets) with bit-exact `0.0` sensitivity & `0.0`
       gradient on masked modalities and unobserved slots (`NaN` / `±1e6` immune).

  2. **`CrossModalContradictionAndConfirmationBlock`**:
     - Explicitly models high-alpha institutional cross-modal interactions across observed pairs
       (`Price <-> News`, `Price <-> Fundamentals`, `Chart <-> Price`) via:
         * Gated **confirmation** (`u_a * u_b` + cosine alignment), and
         * Gated **contradiction / surprise divergence** (smooth Charbonnier `|u_a - u_b|` +
           asymmetric low-rank bilinear interaction `W_a(u_a) * W_b(u_b)`).
     - Strictly masked by `obs_a * obs_b` BEFORE every linear/norm op so missing pairs emit
       bit-exact `0.0` with zero zero-fill hallucination and zero gradient leak, normalized by
       `1 / sqrt(n_obs_pairs + 1.0)` for cross-market gain stability (US vs CN).
     - Optional zero-init identity **Macro -> Asset FiLM** conditioning (`gamma(macro) * x + beta`).

  3. **`EvidentialPrecisionMultimodalFusion`**:
     - Each modality predicts BOTH a latent value embedding `v_m in R^D` AND a calibrated bounded
       FP32 **log-precision / reliability score** `log pi_m(x_m, age_m)` (strictly masked to `-inf`
       when absent, provably strictly decreasing in `age_m` both at init and after training).
     - Fuses via MNAR-query **precision-weighted QK-RMSNorm cross-modal attention** with an
       always-present core self-token anchor (`mask=True` -> strictly finite at `100%` drop),
       optional `CrossModalContradictionAndConfirmationBlock`, and zero-init identity
       **Macro/Regime FiLM conditioning**.
     - Outputs bounded `[0, 1]` **multimodal epistemic disagreement**, **missingness uncertainty**,
       **epistemic risk**, and **multimodal confidence** scalars directly usable for selective
       abstention and Stage-2 risk scaling.

  4. **`CausalCrossModalContrastiveAligner` (`L_cm_align` — Zero Inference Overhead!)**:
     - Strictly within-session (`0` lookahead) cross-sectional **symmetric masked InfoNCE +
       Barlow Twins** between the fast market view (`Prices + Charts`) and the slow/semantic view
       (`Fundamentals + News`) computed ONLY over dual-observed assets (`mask_fast & mask_slow`),
       safely skipping (`0.0` exact, `0` NaNs, `0` host-syncs) when `< 2` dual-observed assets
       exist (e.g., `CN_2013` where News & Fundamentals are 0% observed!).
     - Paired with a **Modality-Dropout Consistency Loss** (`stop_grad(h_full)` teacher ->
       stochastically dropped auxiliary view `h_drop`) so the core `Price` trunk distills rich
       cross-modal representations even on sparse CN or quiet US days!
     - Completely bypassed in `eval()` (`0` inference FLOPs!).

  5. **Non-Invasive Attachment (`attach_multimodal_frontier_to_model`)**:
     - Attaches cleanly onto `F1`, `F2`, `F3`, `F4`, and `3-Mem v3/v4 (M5/M7)` with zero edits
       to existing `src/` files, reversible `.detach()`, `N=0` empty-session guards, exact `0.0`
       masked-modality & masked-slot sensitivity, and `0` host-syncs.
"""

from __future__ import annotations

import contextlib
import math
import types
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

from .blackwell_kernels import fused_cross_sectional_zscore_clip
from .dl_training_sota import RMSNormSOTA
from .frontier_modules_sota import ObservedSlotEncoder

MODALITY_NAMES: tuple[str, ...] = ("prices", "fundamentals", "macro", "news", "charts")
PRICE_IDX: int = 0
FUND_IDX: int = 1
MACRO_IDX: int = 2
NEWS_IDX: int = 3
CHART_IDX: int = 4

FAST_VIEW_INDICES: tuple[int, ...] = (PRICE_IDX, CHART_IDX)
SLOW_VIEW_INDICES: tuple[int, ...] = (FUND_IDX, NEWS_IDX)
DEFAULT_CROSS_MODAL_PAIRS: tuple[tuple[int, int], ...] = (
    (PRICE_IDX, NEWS_IDX),  # Price <-> News (surprise / underreaction / sell-the-news)
    (PRICE_IDX, FUND_IDX),  # Price <-> Fundamentals (quality/value vs momentum dislocation)
    (CHART_IDX, PRICE_IDX),  # Chart <-> Price (candle microstructure vs return confirmation)
)
DEFAULT_STALENESS_HALFLIVES_DAYS: tuple[tuple[float, ...], ...] = (
    (0.25, 1.0, 3.0, 10.0),  # prices: immediate reaction
    (14.0, 45.0, 90.0, 250.0),  # fundamentals: slow quarterly/annual filings
    (5.0, 21.0, 63.0, 180.0),  # macro: regime timescales
    (0.5, 2.0, 7.0, 21.0),  # news: rapid decay over hours/days
    (0.5, 2.0, 5.0, 15.0),  # charts: immediate/short candle patterns
)
MULTIMODAL_FRONTIER_ARMS: tuple[str, ...] = (
    "MM0_base_set_fusion",
    "MM1_staleness_evidential",
    "MM2_crossmodal_interact",
    "MM3_full_cm_align_drop",
)

__all__ = [
    "CHART_IDX",
    "DEFAULT_CROSS_MODAL_PAIRS",
    "DEFAULT_STALENESS_HALFLIVES_DAYS",
    "FAST_VIEW_INDICES",
    "FUND_IDX",
    "MACRO_IDX",
    "MODALITY_NAMES",
    "MULTIMODAL_FRONTIER_ARMS",
    "NEWS_IDX",
    "PRICE_IDX",
    "SLOW_VIEW_INDICES",
    "CausalCrossModalContrastiveAligner",
    "ContinuousStalenessKernel",
    "ContinuousStalenessModalityEncoder",
    "CrossModalContradictionAndConfirmationBlock",
    "EvidentialPrecisionMultimodalFusion",
    "MultimodalFrontierAttachmentHandle",
    "MultimodalFrontierConfig",
    "MultimodalFrontierModule",
    "attach_multimodal_frontier_to_model",
    "featurize_batch_preserving_slot_masks",
]


# ---------------------------------------------------------------------------
# Internal Master-Precision & Zero-Sync Masked Numerical Utilities
# ---------------------------------------------------------------------------


def _calc_dtype(dtype: torch.dtype) -> torch.dtype:
    """Promote BF16/FP16 to FP32 master precision while preserving FP64 references."""
    return torch.float64 if dtype == torch.float64 else torch.float32


def _autocast_disabled(device: torch.device) -> contextlib.AbstractContextManager[Any]:
    dev_type = device.type if device.type in ("cuda", "cpu") else "cpu"
    if not torch.is_autocast_enabled(dev_type):
        return contextlib.nullcontext()
    return torch.amp.autocast(device_type=dev_type, enabled=False)


def _as_calc(t: torch.Tensor, *, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    return t if (t.device == device and t.dtype == dtype) else t.to(device=device, dtype=dtype)


def _inv_softplus(value: float) -> float:
    """Numerically stable inverse of `softplus` for positive parameter initialization."""
    v = max(float(value), 1e-6)
    return v if v > 20.0 else math.log(math.expm1(v))


def _safe_l2_normalize(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Smooth L2 normalization with finite gradient at `x == 0`."""
    return x * torch.rsqrt((x * x).sum(dim=-1, keepdim=True) + float(eps))


def _smooth_compress_features(
    x: torch.Tensor,
    valid_mask: torch.Tensor | None = None,
    *,
    hard_cap: float = 1e4,
) -> torch.Tensor:
    """Order-preserving smooth `asinh` compression preserving large-scale signals (e.g. macro>8).

    Masks invalid/non-finite entries to `0.0` BEFORE `clamp`/`asinh` so masked inputs emit
    exact `0.0` output and `0.0` gradient even under `NaN` or `±1e6`.
    """
    fin = torch.isfinite(x)
    ok = fin if valid_mask is None else (fin & valid_mask)
    x_pre = torch.where(ok, x, 0.0)
    compressed = torch.asinh(x_pre.clamp(-float(hard_cap), float(hard_cap)))
    return torch.where(ok, compressed, 0.0)


def _stable_masked_softmax(
    logits: torch.Tensor,
    valid_mask: torch.Tensor,
    *,
    dim: int = -1,
) -> torch.Tensor:
    """Shift-by-max masked softmax in master precision with zero `-inf + inf` NaN leaks."""
    has_any = valid_mask.any(dim=dim, keepdim=True)
    raw_max = torch.where(valid_mask, logits, float("-inf")).max(dim=dim, keepdim=True).values
    safe_max = torch.where(has_any, raw_max, 0.0)
    shifted = torch.where(valid_mask, logits - safe_max, 0.0)
    exp_s = torch.where(valid_mask, torch.exp(shifted), 0.0)
    denom = exp_s.sum(dim=dim, keepdim=True).clamp_min(1e-12)
    return torch.where(valid_mask & has_any, exp_s / denom, 0.0)


def _linear_calc(
    x: torch.Tensor,
    layer: nn.Linear,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Execute `nn.Linear` in explicit master precision (`FP32`/`FP64`)."""
    w = _as_calc(layer.weight, device=device, dtype=dtype)
    b = _as_calc(layer.bias, device=device, dtype=dtype) if layer.bias is not None else None
    return F.linear(x, w, b)


def _resolve_arm_key(arm: str) -> str:
    norm = str(arm).strip().lower()
    mapping = {
        "mm0": "MM0_base_set_fusion",
        "mm0_base_set_fusion": "MM0_base_set_fusion",
        "mm1": "MM1_staleness_evidential",
        "mm1_staleness_evidential": "MM1_staleness_evidential",
        "mm2": "MM2_crossmodal_interact",
        "mm2_crossmodal_interact": "MM2_crossmodal_interact",
        "mm3": "MM3_full_cm_align_drop",
        "mm3_full_cm_align_drop": "MM3_full_cm_align_drop",
    }
    if norm not in mapping:
        raise ValueError(
            f"Unknown multimodal frontier arm {arm!r}; valid: {MULTIMODAL_FRONTIER_ARMS}"
        )
    return mapping[norm]


@dataclass(frozen=True)
class MultimodalFrontierConfig:
    """Immutable configuration controlling the 4-arm Multimodal Frontier ablation ladder."""

    arm: str = "MM3_full_cm_align_drop"
    hidden_dim: int = 128
    n_modalities: int = 5
    n_heads: int = 4
    n_timescales: int = 4
    max_staleness_days: float = 600.0
    use_staleness_kernel: bool = True
    use_evidential_precision: bool = True
    use_macro_film: bool = True
    use_cross_modal_interactions: bool = True
    use_contrastive_aligner: bool = True
    use_modality_dropout_consistency: bool = True
    cross_modal_pairs: tuple[tuple[int, int], ...] = DEFAULT_CROSS_MODAL_PAIRS
    interaction_dim: int | None = None
    bilinear_rank: int | None = None
    max_log_precision: float = 4.0
    cm_align_proj_dim: int | None = None
    cm_align_temperature: float = 0.15
    cm_align_barlow_lambda: float = 5e-3
    cm_align_w_infonce: float = 1.0
    cm_align_w_barlow: float = 0.5
    cm_align_w_drop_cons: float = 0.5
    cm_align_drop_prob: float = 0.35
    cm_align_weight: float = 0.03
    max_nce_assets: int = 512
    mnar_placebo_shuffle: bool = False
    eps: float = 1e-6

    def __post_init__(self) -> None:
        if self.hidden_dim < 4:
            raise ValueError(f"hidden_dim must be >= 4; got {self.hidden_dim}")
        if self.n_modalities < 2:
            raise ValueError(f"n_modalities must be >= 2; got {self.n_modalities}")
        if self.n_heads < 1 or self.hidden_dim % self.n_heads != 0:
            raise ValueError(
                f"hidden_dim ({self.hidden_dim}) must be divisible by n_heads ({self.n_heads})"
            )
        if self.n_timescales < 1:
            raise ValueError(f"n_timescales must be >= 1; got {self.n_timescales}")
        if self.max_staleness_days <= 0.0:
            raise ValueError("max_staleness_days must be > 0")
        if self.max_log_precision <= 0.0:
            raise ValueError("max_log_precision must be > 0")
        if self.cm_align_temperature <= 0.0:
            raise ValueError("cm_align_temperature must be > 0")
        if not (0.0 <= self.cm_align_drop_prob < 1.0):
            raise ValueError("cm_align_drop_prob must lie in [0, 1)")
        if self.cm_align_weight < 0.0:
            raise ValueError("cm_align_weight must be >= 0")

    @classmethod
    def from_arm(
        cls,
        arm: str,
        *,
        hidden_dim: int = 128,
        n_heads: int | None = None,
        **kwargs: Any,
    ) -> MultimodalFrontierConfig:
        """Build a matched configuration for one of `MM0..MM3`."""
        resolved = _resolve_arm_key(arm)
        eff_heads = (
            int(n_heads)
            if n_heads is not None
            else (4 if hidden_dim % 4 == 0 else (2 if hidden_dim % 2 == 0 else 1))
        )
        if resolved == "MM0_base_set_fusion":
            flags: dict[str, Any] = dict(
                use_staleness_kernel=False,
                use_evidential_precision=False,
                use_macro_film=False,
                use_cross_modal_interactions=False,
                use_contrastive_aligner=False,
                use_modality_dropout_consistency=False,
            )
        elif resolved == "MM1_staleness_evidential":
            flags = dict(
                use_staleness_kernel=True,
                use_evidential_precision=True,
                use_macro_film=True,
                use_cross_modal_interactions=False,
                use_contrastive_aligner=False,
                use_modality_dropout_consistency=False,
            )
        elif resolved == "MM2_crossmodal_interact":
            flags = dict(
                use_staleness_kernel=True,
                use_evidential_precision=True,
                use_macro_film=True,
                use_cross_modal_interactions=True,
                use_contrastive_aligner=False,
                use_modality_dropout_consistency=False,
            )
        else:
            flags = dict(
                use_staleness_kernel=True,
                use_evidential_precision=True,
                use_macro_film=True,
                use_cross_modal_interactions=True,
                use_contrastive_aligner=True,
                use_modality_dropout_consistency=True,
            )
        flags.update(kwargs)
        return cls(arm=resolved, hidden_dim=int(hidden_dim), n_heads=eff_heads, **flags)


# ---------------------------------------------------------------------------
# 1. ContinuousStalenessKernel & ContinuousStalenessModalityEncoder
# ---------------------------------------------------------------------------


class ContinuousStalenessKernel(nn.Module):
    """Learnable multi-timescale continuous exponential decay `exp(-lambda_{m,k} * log(1+age_m))`.

    Guarantees:
      - `freshness(age=0) == 1.0`, `log_freshness(age=0) == 0.0` identically.
      - Provably strictly monotonically decreasing in `age_m` for ALL parameter states
        because every `lambda_{m,k} > 0` and convex mixture weights `w_{m,k} > 0`.
      - Bit-exact `0.0` on absent modalities (`mask == 0`) with zero `NaN` leakage from masked ages.
    """

    def __init__(
        self,
        n_modalities: int = 5,
        n_timescales: int = 4,
        *,
        max_staleness_days: float = 600.0,
        halflives_days: Sequence[Sequence[float]] | None = None,
    ) -> None:
        super().__init__()
        if n_modalities < 1 or n_timescales < 1:
            raise ValueError("n_modalities and n_timescales must be >= 1")
        if max_staleness_days <= 0.0:
            raise ValueError("max_staleness_days must be > 0")

        self.n_modalities = int(n_modalities)
        self.n_timescales = int(n_timescales)
        self.max_staleness_days = float(max_staleness_days)

        # Build domain-calibrated initial decay rates per (modality, timescale)
        raw_grid = torch.zeros((self.n_modalities, self.n_timescales), dtype=torch.float32)
        src_hl = halflives_days if halflives_days is not None else DEFAULT_STALENESS_HALFLIVES_DAYS
        for m in range(self.n_modalities):
            row_hl = src_hl[m] if m < len(src_hl) else src_hl[-1]
            for k in range(self.n_timescales):
                if k < len(row_hl):
                    hl = float(row_hl[k])
                else:
                    hl = float(row_hl[-1]) * (2.0 ** (k - len(row_hl) + 1))
                hl = max(hl, 0.05)
                rate = math.log(2.0) / math.log1p(hl)
                raw_grid[m, k] = _inv_softplus(rate)

        self.router_decay_raw = nn.Parameter(raw_grid)
        self.router_mix_logits = nn.Parameter(
            torch.zeros((self.n_modalities, self.n_timescales), dtype=torch.float32)
        )

    def decay_rates(self, *, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        """Return strictly positive decay rates `lambda [M, K]`."""
        return F.softplus(self.router_decay_raw.to(device=device, dtype=dtype)) + 1e-3

    def forward(
        self,
        modality_age: torch.Tensor | None,
        modality_mask: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Compute `(decay_basis [N, M, K], freshness [N, M], log_freshness [N, M])`."""
        n_assets = int(modality_mask.shape[0])
        device = modality_mask.device
        orig_dtype = modality_mask.dtype if modality_mask.is_floating_point() else torch.float32
        calc_dt = _calc_dtype(orig_dtype)

        with _autocast_disabled(device):
            m_raw = modality_mask.to(device=device, dtype=calc_dt)
            mask_bool = torch.isfinite(m_raw) & (m_raw > 0.5)

            if n_assets == 0:
                return dict(
                    decay_basis=torch.empty(
                        (0, self.n_modalities, self.n_timescales), device=device, dtype=orig_dtype
                    ),
                    freshness=torch.empty((0, self.n_modalities), device=device, dtype=orig_dtype),
                    log_freshness=torch.empty(
                        (0, self.n_modalities), device=device, dtype=orig_dtype
                    ),
                )

            zeros_nm = torch.zeros((n_assets, self.n_modalities), device=device, dtype=calc_dt)
            if modality_age is None:
                age_clean = zeros_nm
            else:
                age_raw = modality_age.to(device=device, dtype=calc_dt)
                age_clean = torch.where(
                    mask_bool & torch.isfinite(age_raw),
                    age_raw.clamp(0.0, self.max_staleness_days),
                    zeros_nm,
                )

            log_age = torch.log1p(age_clean)  # [N, M]
            rates = self.decay_rates(device=device, dtype=calc_dt)  # [M, K]
            expon = (log_age.unsqueeze(-1) * rates.unsqueeze(0)).clamp(0.0, 20.0)
            zeros_nmk = torch.zeros(
                (n_assets, self.n_modalities, self.n_timescales), device=device, dtype=calc_dt
            )
            decay_basis = torch.where(mask_bool.unsqueeze(-1), torch.exp(-expon), zeros_nmk)

            mix_w = torch.softmax(
                self.router_mix_logits.to(device=device, dtype=calc_dt), dim=-1
            )  # [M, K]
            fresh_raw = (decay_basis * mix_w.unsqueeze(0)).sum(dim=-1).clamp(1e-6, 1.0)
            freshness = torch.where(mask_bool, fresh_raw, zeros_nm)
            log_freshness = torch.where(mask_bool, torch.log(fresh_raw), zeros_nm)

        return dict(
            decay_basis=decay_basis.to(dtype=orig_dtype),
            freshness=freshness.to(dtype=orig_dtype),
            log_freshness=log_freshness.to(dtype=orig_dtype),
        )


def _encode_slot_modality_strict(
    encoder: ObservedSlotEncoder,
    raw_val: torch.Tensor | None,
    mod_present_col: torch.Tensor,
    *,
    n_assets: int,
    raw_dim: int,
    obs_mask: torch.Tensor | None,
    age_col: torch.Tensor | None,
    is_packed_v31: bool,
    max_staleness_days: float,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Bit-exact NaN/±1e6-isolated ObservedSlotEncoder invocation for any slot modality."""
    if n_assets == 0:
        return torch.empty((0, encoder.hidden_dim), device=device, dtype=dtype)
    if raw_val is None:
        z_in = torch.zeros((n_assets, raw_dim), device=device, dtype=dtype)
        z_obs = torch.zeros((n_assets, encoder.n_slots), device=device, dtype=dtype)
        out_z = encoder(z_in) if is_packed_v31 else encoder(z_in, obs_mask=z_obs)
        return torch.where(mod_present_col, out_z, torch.zeros_like(out_z))

    x_t = raw_val.to(device=device, dtype=dtype)
    if is_packed_v31 and x_t.shape[-1] == 3 * encoder.n_slots:
        v_raw, o_raw, la_raw = torch.split(x_t, encoder.n_slots, dim=-1)
        o_ok = mod_present_col & torch.isfinite(o_raw) & (o_raw > 0.5) & torch.isfinite(v_raw)
        v_safe = torch.where(o_ok, v_raw, torch.zeros_like(v_raw))
        la_safe = torch.where(
            o_ok & torch.isfinite(la_raw),
            la_raw.clamp(0.0, math.log1p(max_staleness_days)),
            torch.zeros_like(la_raw),
        )
        out = encoder(v_safe, obs_mask=o_ok.to(dtype=dtype), log_ages=la_safe)
        return torch.where(mod_present_col, out, torch.zeros_like(out))

    # Dense or partially-masked feature vector with optional pre-imputation `obs_mask`
    x_fin = torch.isfinite(x_t)
    slot_ok = mod_present_col.expand(-1, x_t.shape[-1]) & x_fin
    if obs_mask is not None and obs_mask.shape == x_t.shape:
        om_t = obs_mask.to(device=device)
        slot_ok = slot_ok & torch.isfinite(om_t) & (om_t > 0.5)
    x_safe = _smooth_compress_features(x_t, slot_ok)
    log_ages: torch.Tensor | None = None
    if age_col is not None:
        ag = age_col.to(device=device, dtype=dtype)
        ag_clean = torch.where(
            mod_present_col & torch.isfinite(ag),
            ag.clamp(0.0, max_staleness_days),
            torch.zeros_like(ag),
        )
        log_ages = torch.log1p(ag_clean).expand(-1, x_t.shape[-1])
    out = encoder(x_safe, obs_mask=slot_ok.to(dtype=dtype), log_ages=log_ages)
    return torch.where(mod_present_col, out, torch.zeros_like(out))


class ContinuousStalenessModalityEncoder(nn.Module):
    """All-5-modality slot-mask-preserving encoder + multi-timescale continuous staleness basis.

    Uses `ObservedSlotEncoder` across all 5 modalities (auto-detecting packed `encoded_v31_78`
    and `encoded_v31_420` triplets as well as explicit `*_obs_mask` pre-imputation masks) and
    modulates present tokens with multi-timescale continuous staleness decay features.
    """

    def __init__(
        self,
        *,
        prices_dim: int,
        fundamentals_dim: int,
        macro_dim: int,
        news_dim: int,
        charts_dim: int,
        hidden_dim: int,
        n_timescales: int = 4,
        max_staleness_days: float = 600.0,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.prices_dim = int(prices_dim)
        self.fundamentals_dim = int(fundamentals_dim)
        self.macro_dim = int(macro_dim)
        self.news_dim = int(news_dim)
        self.charts_dim = int(charts_dim)
        self.hidden_dim = int(hidden_dim)
        self.n_timescales = int(n_timescales)
        self.max_staleness_days = float(max_staleness_days)

        self._fund_packed = self.fundamentals_dim == 78
        self._macro_packed = self.macro_dim == 420
        f_slots = 26 if self._fund_packed else self.fundamentals_dim
        m_slots = 140 if self._macro_packed else self.macro_dim

        self.enc_prices = ObservedSlotEncoder(
            n_slots=self.prices_dim,
            hidden_dim=self.hidden_dim,
            max_staleness_days=self.max_staleness_days,
            staleness_halflife_days=3.0,
            eps=eps,
        )
        self.enc_fundamentals = ObservedSlotEncoder(
            n_slots=f_slots,
            hidden_dim=self.hidden_dim,
            max_staleness_days=self.max_staleness_days,
            staleness_halflife_days=63.0,
            eps=eps,
        )
        self.enc_macro = ObservedSlotEncoder(
            n_slots=m_slots,
            hidden_dim=self.hidden_dim,
            max_staleness_days=self.max_staleness_days,
            staleness_halflife_days=30.0,
            eps=eps,
        )
        self.enc_news = ObservedSlotEncoder(
            n_slots=self.news_dim,
            hidden_dim=self.hidden_dim,
            max_staleness_days=self.max_staleness_days,
            staleness_halflife_days=3.0,
            eps=eps,
        )
        self.enc_charts = ObservedSlotEncoder(
            n_slots=self.charts_dim,
            hidden_dim=self.hidden_dim,
            max_staleness_days=self.max_staleness_days,
            staleness_halflife_days=3.0,
            eps=eps,
        )

        self.staleness_kernel = ContinuousStalenessKernel(
            n_modalities=5,
            n_timescales=self.n_timescales,
            max_staleness_days=self.max_staleness_days,
        )
        # Encodes multi-timescale staleness deviation (decay_basis - 1.0 == 0.0 when age == 0!)
        self.staleness_proj = nn.Linear(self.n_timescales, self.hidden_dim, bias=False)
        nn.init.normal_(self.staleness_proj.weight, std=0.05 / math.sqrt(float(self.n_timescales)))
        self.out_norm = RMSNormSOTA(self.hidden_dim, eps=eps)

    def apply_staleness(
        self,
        mod_tokens: torch.Tensor,
        modality_mask: torch.Tensor,
        modality_age: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Enrich pre-encoded `[N, 5, D]` tokens with continuous multi-timescale staleness."""
        device, orig_dtype = mod_tokens.device, mod_tokens.dtype
        calc_dt = _calc_dtype(orig_dtype)
        k_out = self.staleness_kernel(modality_age, modality_mask)
        if mod_tokens.shape[0] == 0:
            return mod_tokens, k_out
        with _autocast_disabled(device):
            m_raw = modality_mask.to(device=device, dtype=calc_dt)
            tok_c = mod_tokens.to(dtype=calc_dt)
            mask_bool = torch.isfinite(m_raw) & (m_raw > 0.5) & torch.isfinite(tok_c).all(dim=-1)
            clean_tok = torch.where(mask_bool.unsqueeze(-1), tok_c, torch.zeros_like(tok_c))
            basis = k_out["decay_basis"].to(dtype=calc_dt)  # [N, M, K]
            # Deviation from fresh (0.0 at age=0, negative when stale, exact 0.0 when absent)
            stale_dev = torch.where(mask_bool.unsqueeze(-1), basis - 1.0, torch.zeros_like(basis))
            delta = _linear_calc(stale_dev, self.staleness_proj, device=device, dtype=calc_dt)
            enriched = self.out_norm(clean_tok + delta)
            out_c = torch.where(mask_bool.unsqueeze(-1), enriched, torch.zeros_like(enriched))
        return out_c.to(dtype=orig_dtype), k_out

    def forward(
        self,
        batch: dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        """Encode raw 5-modality batch dict -> `(mod_tokens [N, 5, D], mod_mask [N, 5], diag)`."""
        prices = batch["prices"]
        n_assets = int(prices.shape[0])
        device, dtype = prices.device, prices.dtype

        raw_mask = batch.get("modality_mask")
        if raw_mask is None:
            mask = torch.ones((n_assets, 5), device=device, dtype=dtype)
        else:
            rm = raw_mask.to(device=device, dtype=dtype)
            mask = torch.where(torch.isfinite(rm), rm.clamp(0.0, 1.0), torch.zeros_like(rm))
        mask_bool = mask > 0.5

        raw_age = batch.get("modality_age")
        age_t: torch.Tensor | None = None
        if isinstance(raw_age, torch.Tensor) and raw_age.shape[0] == n_assets:
            ag = raw_age.to(device=device, dtype=dtype)
            age_t = torch.where(
                mask_bool & torch.isfinite(ag),
                ag.clamp(0.0, self.max_staleness_days),
                torch.zeros_like(ag),
            )

        m0 = _encode_slot_modality_strict(
            self.enc_prices,
            prices,
            mask_bool[:, PRICE_IDX : PRICE_IDX + 1],
            n_assets=n_assets,
            raw_dim=self.prices_dim,
            obs_mask=batch.get("prices_obs_mask"),
            age_col=age_t[:, PRICE_IDX : PRICE_IDX + 1] if age_t is not None else None,
            is_packed_v31=False,
            max_staleness_days=self.max_staleness_days,
            device=device,
            dtype=dtype,
        )
        m1 = _encode_slot_modality_strict(
            self.enc_fundamentals,
            batch.get("fundamentals"),
            mask_bool[:, FUND_IDX : FUND_IDX + 1],
            n_assets=n_assets,
            raw_dim=self.fundamentals_dim,
            obs_mask=batch.get("fundamentals_obs_mask"),
            age_col=age_t[:, FUND_IDX : FUND_IDX + 1] if age_t is not None else None,
            is_packed_v31=self._fund_packed,
            max_staleness_days=self.max_staleness_days,
            device=device,
            dtype=dtype,
        )
        m2 = _encode_slot_modality_strict(
            self.enc_macro,
            batch.get("macro"),
            mask_bool[:, MACRO_IDX : MACRO_IDX + 1],
            n_assets=n_assets,
            raw_dim=self.macro_dim,
            obs_mask=batch.get("macro_obs_mask"),
            age_col=age_t[:, MACRO_IDX : MACRO_IDX + 1] if age_t is not None else None,
            is_packed_v31=self._macro_packed,
            max_staleness_days=self.max_staleness_days,
            device=device,
            dtype=dtype,
        )
        m3 = _encode_slot_modality_strict(
            self.enc_news,
            batch.get("news"),
            mask_bool[:, NEWS_IDX : NEWS_IDX + 1],
            n_assets=n_assets,
            raw_dim=self.news_dim,
            obs_mask=batch.get("news_obs_mask"),
            age_col=age_t[:, NEWS_IDX : NEWS_IDX + 1] if age_t is not None else None,
            is_packed_v31=False,
            max_staleness_days=self.max_staleness_days,
            device=device,
            dtype=dtype,
        )
        m4 = _encode_slot_modality_strict(
            self.enc_charts,
            batch.get("charts"),
            mask_bool[:, CHART_IDX : CHART_IDX + 1],
            n_assets=n_assets,
            raw_dim=self.charts_dim,
            obs_mask=batch.get("charts_obs_mask"),
            age_col=age_t[:, CHART_IDX : CHART_IDX + 1] if age_t is not None else None,
            is_packed_v31=False,
            max_staleness_days=self.max_staleness_days,
            device=device,
            dtype=dtype,
        )

        tokens = torch.stack([m0, m1, m2, m3, m4], dim=1)  # [N, 5, D]
        tokens = torch.where(mask_bool.unsqueeze(-1), tokens, torch.zeros_like(tokens))
        tokens_enriched, stale_diag = self.apply_staleness(tokens, mask, modality_age=age_t)
        return tokens_enriched, mask, stale_diag


# ---------------------------------------------------------------------------
# 2. CrossModalContradictionAndConfirmationBlock
# ---------------------------------------------------------------------------


class _SinglePairInteraction(nn.Module):
    """Explicit confirmation (`u_a * u_b`) & contradiction (`|u_a - u_b|` + bilinear) for 1 pair."""

    def __init__(
        self,
        hidden_dim: int,
        *,
        interaction_dim: int,
        bilinear_rank: int,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.interaction_dim = int(interaction_dim)
        self.bilinear_rank = int(bilinear_rank)
        self.eps = float(eps)

        self.norm_a = RMSNormSOTA(self.hidden_dim, eps=self.eps)
        self.norm_b = RMSNormSOTA(self.hidden_dim, eps=self.eps)
        # Bias-free projections into shared interaction space (preserve exact 0 on absent rows)
        self.proj_a = nn.Linear(self.hidden_dim, self.interaction_dim, bias=False)
        self.proj_b = nn.Linear(self.hidden_dim, self.interaction_dim, bias=False)

        # Confirmation branch: aligned `u_a * u_b` gated by alignment score
        self.router_conf_gate = nn.Linear(self.interaction_dim + 1, self.interaction_dim)
        self.out_conf = nn.Linear(self.interaction_dim, self.hidden_dim, bias=False)
        nn.init.normal_(self.out_conf.weight, std=0.10 / math.sqrt(float(self.interaction_dim)))

        # Contradiction / surprise divergence branch: smooth `|u_a - u_b|` + asymmetric bilinear
        self.bilin_a = nn.Linear(self.interaction_dim, self.bilinear_rank, bias=False)
        self.bilin_b = nn.Linear(self.interaction_dim, self.bilinear_rank, bias=False)
        div_dim = self.interaction_dim + self.bilinear_rank
        self.router_contra_gate = nn.Linear(div_dim + 1, div_dim)
        self.out_contra = nn.Linear(div_dim, self.hidden_dim, bias=False)
        nn.init.normal_(self.out_contra.weight, std=0.10 / math.sqrt(float(div_dim)))

    def forward(
        self,
        h_a: torch.Tensor,
        h_b: torch.Tensor,
        pair_obs: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute strictly `pair_obs`-masked `(delta [N, D], confirm [N], contra [N])`."""
        device, calc_dt = h_a.device, h_a.dtype
        n_assets = int(h_a.shape[0])
        p_col = pair_obs.unsqueeze(-1)  # [N, 1]
        zeros_d = torch.zeros((n_assets, self.hidden_dim), device=device, dtype=calc_dt)
        zeros_i = torch.zeros((n_assets, self.interaction_dim), device=device, dtype=calc_dt)
        zeros_1 = torch.zeros((n_assets, 1), device=device, dtype=calc_dt)

        # Pre-isolate BEFORE any norm or linear op -> exact 0.0 sensitivity & 0.0 gradient
        ha_clean = torch.where(p_col, h_a, zeros_d)
        hb_clean = torch.where(p_col, h_b, zeros_d)

        ua = torch.where(
            p_col,
            _linear_calc(self.norm_a(ha_clean), self.proj_a, device=device, dtype=calc_dt),
            zeros_i,
        )
        ub = torch.where(
            p_col,
            _linear_calc(self.norm_b(hb_clean), self.proj_b, device=device, dtype=calc_dt),
            zeros_i,
        )

        ua_u = _safe_l2_normalize(ua, eps=self.eps)
        ub_u = _safe_l2_normalize(ub, eps=self.eps)
        cos_raw = (ua_u * ub_u).sum(dim=-1, keepdim=True).clamp(-1.0, 1.0)
        cos_ab = torch.where(p_col, cos_raw, zeros_1)

        # 1) Confirmation path: aligned elementwise product `ua * ub`
        conf_feat = torch.where(p_col, ua * ub, zeros_i)
        conf_g = torch.sigmoid(
            _linear_calc(
                torch.cat([conf_feat, cos_ab], dim=-1),
                self.router_conf_gate,
                device=device,
                dtype=calc_dt,
            )
        )
        h_conf = _linear_calc(conf_feat * conf_g, self.out_conf, device=device, dtype=calc_dt)

        # 2) Contradiction / surprise divergence path: smooth Charbonnier |ua - ub| + bilinear
        diff = ua - ub
        abs_diff = torch.sqrt(diff * diff + (self.eps * self.eps)) - self.eps
        abs_diff = torch.where(p_col, abs_diff, zeros_i)
        bilin = _linear_calc(ua, self.bilin_a, device=device, dtype=calc_dt) * _linear_calc(
            ub, self.bilin_b, device=device, dtype=calc_dt
        )
        bilin = torch.where(p_col, bilin, torch.zeros_like(bilin))
        div_feat = torch.cat([abs_diff, bilin], dim=-1)
        contra_g = torch.sigmoid(
            _linear_calc(
                torch.cat([div_feat, torch.where(p_col, 1.0 - cos_ab, zeros_1)], dim=-1),
                self.router_contra_gate,
                device=device,
                dtype=calc_dt,
            )
        )
        h_contra = _linear_calc(div_feat * contra_g, self.out_contra, device=device, dtype=calc_dt)

        delta = torch.where(p_col, h_conf + h_contra, zeros_d)
        confirm_s = torch.where(pair_obs, 0.5 * (1.0 + cos_ab.squeeze(-1)), zeros_1.squeeze(-1))
        contra_s = torch.where(pair_obs, 0.5 * (1.0 - cos_ab.squeeze(-1)), zeros_1.squeeze(-1))
        return delta, confirm_s, contra_s


class CrossModalContradictionAndConfirmationBlock(nn.Module):
    """Gated pairwise cross-modal confirmation & surprise-divergence + Macro->Asset FiLM.

    Explicitly models `(Price<->News, Price<->Fundamentals, Chart<->Price)` strictly masked by
    `obs_a * obs_b` (missing pairs emit bit-exact `0.0` with zero hallucination) and optional
    zero-init identity Macro->Asset FiLM conditioning (`gamma(macro) * h + beta(macro)`).
    """

    def __init__(
        self,
        hidden_dim: int,
        *,
        n_modalities: int = 5,
        pairs: Sequence[tuple[int, int]] = DEFAULT_CROSS_MODAL_PAIRS,
        interaction_dim: int | None = None,
        bilinear_rank: int | None = None,
        apply_macro_film: bool = True,
        macro_idx: int = MACRO_IDX,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        if hidden_dim < 4:
            raise ValueError(f"hidden_dim must be >= 4; got {hidden_dim}")
        self.hidden_dim = int(hidden_dim)
        self.n_modalities = int(n_modalities)
        self.pairs: tuple[tuple[int, int], ...] = tuple((int(a), int(b)) for a, b in pairs)
        for a, b in self.pairs:
            if not (0 <= a < self.n_modalities and 0 <= b < self.n_modalities and a != b):
                raise ValueError(
                    f"Invalid modality pair ({a}, {b}) for n_modalities={n_modalities}"
                )
        self.interaction_dim = (
            int(interaction_dim) if interaction_dim is not None else max(16, self.hidden_dim // 2)
        )
        self.bilinear_rank = (
            int(bilinear_rank) if bilinear_rank is not None else max(8, self.interaction_dim // 2)
        )
        self.apply_macro_film = bool(apply_macro_film)
        self.macro_idx = int(macro_idx)
        self.eps = float(eps)

        self.pair_blocks = nn.ModuleList(
            [
                _SinglePairInteraction(
                    self.hidden_dim,
                    interaction_dim=self.interaction_dim,
                    bilinear_rank=self.bilinear_rank,
                    eps=self.eps,
                )
                for _ in self.pairs
            ]
        )

        if self.apply_macro_film:
            self.macro_norm = RMSNormSOTA(self.hidden_dim, eps=self.eps)
            # Single linear layer zero-init -> exact identity at step 0 + live step-0 gradients!
            self.macro_film = nn.Linear(self.hidden_dim, 2 * self.hidden_dim)
            nn.init.zeros_(self.macro_film.weight)
            nn.init.zeros_(self.macro_film.bias)
        else:
            self.macro_norm = None
            self.macro_film = None

    def forward(
        self,
        mod_tokens: torch.Tensor,
        mod_mask: torch.Tensor,
        *,
        fused_in: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Compute cross-modal interaction output (or residual delta if `fused_in is None`)."""
        if mod_tokens.ndim != 3 or mod_tokens.shape[1] != self.n_modalities:
            raise ValueError(
                f"mod_tokens must have shape [N, {self.n_modalities}, {self.hidden_dim}]; "
                f"got {tuple(mod_tokens.shape)}"
            )
        n_assets = int(mod_tokens.shape[0])
        n_pairs = len(self.pairs)
        device, orig_dtype = mod_tokens.device, mod_tokens.dtype
        calc_dt = _calc_dtype(orig_dtype)

        if n_assets == 0:
            empty_out = torch.empty((0, self.hidden_dim), device=device, dtype=orig_dtype)
            empty_p = torch.empty((0, n_pairs), device=device, dtype=orig_dtype)
            empty_n = torch.empty((0,), device=device, dtype=orig_dtype)
            return empty_out, dict(
                pair_confirmation=empty_p,
                pair_contradiction=empty_p,
                pair_obs_mask=empty_p,
                mean_contradiction=empty_n,
                interaction_norm=empty_n,
            )

        with _autocast_disabled(device):
            m_raw = mod_mask.to(device=device, dtype=calc_dt)
            tok_c = mod_tokens.to(dtype=calc_dt)
            tok_fin = torch.isfinite(tok_c).all(dim=-1)
            mask_bool = torch.isfinite(m_raw) & (m_raw > 0.5) & tok_fin  # [N, M]
            clean_tok = torch.where(mask_bool.unsqueeze(-1), tok_c, torch.zeros_like(tok_c))

            delta_sum = torch.zeros((n_assets, self.hidden_dim), device=device, dtype=calc_dt)
            obs_cnt = torch.zeros((n_assets, 1), device=device, dtype=calc_dt)
            conf_list: list[torch.Tensor] = []
            contra_list: list[torch.Tensor] = []
            pobs_list: list[torch.Tensor] = []

            for p_idx, (idx_a, idx_b) in enumerate(self.pairs):
                pair_obs = mask_bool[:, idx_a] & mask_bool[:, idx_b]  # [N]
                p_delta, p_conf, p_contra = self.pair_blocks[p_idx](
                    clean_tok[:, idx_a], clean_tok[:, idx_b], pair_obs
                )
                delta_sum = delta_sum + p_delta
                p_f = pair_obs.to(dtype=calc_dt)
                obs_cnt = obs_cnt + p_f.unsqueeze(-1)
                conf_list.append(p_conf)
                contra_list.append(p_contra)
                pobs_list.append(p_f)

            # Variance-stabilized scaling: exact 0.0 when 0 pairs observed
            has_pair = obs_cnt > 0.5
            inter_delta = torch.where(
                has_pair, delta_sum * torch.rsqrt(obs_cnt + 1.0), torch.zeros_like(delta_sum)
            )

            pair_conf = (
                torch.stack(conf_list, dim=-1)
                if conf_list
                else torch.zeros((n_assets, 0), device=device, dtype=calc_dt)
            )
            pair_contra = (
                torch.stack(contra_list, dim=-1)
                if contra_list
                else torch.zeros((n_assets, 0), device=device, dtype=calc_dt)
            )
            pair_obs_mat = (
                torch.stack(pobs_list, dim=-1)
                if pobs_list
                else torch.zeros((n_assets, 0), device=device, dtype=calc_dt)
            )
            obs_cnt_1d = obs_cnt.squeeze(-1)
            mean_contra = torch.where(
                obs_cnt_1d > 0.5,
                (pair_contra * pair_obs_mat).sum(dim=-1) / obs_cnt_1d.clamp_min(1.0),
                torch.zeros((n_assets,), device=device, dtype=calc_dt),
            )

            if fused_in is not None:
                base_raw = fused_in.to(device=device, dtype=calc_dt)
                base_c = torch.where(torch.isfinite(base_raw), base_raw, torch.zeros_like(base_raw))
                combined = base_c + inter_delta
                if (
                    self.apply_macro_film
                    and self.macro_film is not None
                    and self.macro_norm is not None
                ):
                    macro_ok = mask_bool[:, self.macro_idx].unsqueeze(-1)  # [N, 1]
                    m_clean = torch.where(
                        macro_ok, clean_tok[:, self.macro_idx], torch.zeros_like(base_c)
                    )
                    m_norm = self.macro_norm(m_clean)
                    film_raw = _linear_calc(m_norm, self.macro_film, device=device, dtype=calc_dt)
                    dg, db = film_raw.chunk(2, dim=-1)
                    gamma = torch.where(macro_ok, 1.0 + 0.5 * torch.tanh(dg), torch.ones_like(dg))
                    beta = torch.where(macro_ok, 0.5 * torch.tanh(db), torch.zeros_like(db))
                    out_c = gamma * combined + beta
                else:
                    out_c = combined
            else:
                out_c = inter_delta

            inter_norm = torch.sqrt(inter_delta.detach().pow(2).mean(dim=-1) + 1e-12)
            inter_norm = torch.where(has_pair.squeeze(-1), inter_norm, torch.zeros_like(inter_norm))

        diag = dict(
            pair_confirmation=pair_conf.to(dtype=orig_dtype),
            pair_contradiction=pair_contra.to(dtype=orig_dtype),
            pair_obs_mask=pair_obs_mat.to(dtype=orig_dtype),
            mean_contradiction=mean_contra.to(dtype=orig_dtype),
            interaction_norm=inter_norm.to(dtype=orig_dtype),
        )
        return out_c.to(dtype=orig_dtype), diag


# ---------------------------------------------------------------------------
# 3. EvidentialPrecisionMultimodalFusion
# ---------------------------------------------------------------------------


class EvidentialPrecisionMultimodalFusion(nn.Module):
    """Precision-weighted cross-modal attention + Macro FiLM + epistemic confidence scalar.

    Each modality predicts BOTH a latent value embedding `v_m` AND a calibrated bounded FP32
    log-precision `log pi_m(x_m, age_m)` (strictly `-inf` when absent, strictly monotonic in
    freshness via positive staleness weights). Fuses over `[core_anchor, M modalities]` via
    precision-weighted QK-RMSNorm cross-attention, optional pairwise confirmation/contradiction,
    and zero-init identity Macro/Regime FiLM conditioning.
    """

    def __init__(
        self,
        hidden_dim: int,
        *,
        n_modalities: int = 5,
        n_heads: int = 4,
        n_timescales: int = 4,
        max_staleness_days: float = 600.0,
        max_log_precision: float = 4.0,
        use_staleness_kernel: bool = True,
        use_evidential_precision: bool = True,
        use_macro_film: bool = True,
        use_cross_modal_interactions: bool = True,
        cross_modal_pairs: Sequence[tuple[int, int]] = DEFAULT_CROSS_MODAL_PAIRS,
        interaction_dim: int | None = None,
        bilinear_rank: int | None = None,
        mnar_placebo_shuffle: bool = False,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        if hidden_dim < 4:
            raise ValueError(f"hidden_dim must be >= 4; got {hidden_dim}")
        if n_modalities < 2:
            raise ValueError(f"n_modalities must be >= 2; got {n_modalities}")
        if n_heads < 1 or hidden_dim % n_heads != 0:
            raise ValueError(f"hidden_dim ({hidden_dim}) must be divisible by n_heads ({n_heads})")
        if max_log_precision <= 0.0:
            raise ValueError("max_log_precision must be > 0")

        self.hidden_dim = int(hidden_dim)
        self.n_modalities = int(n_modalities)
        self.n_heads = int(n_heads)
        self.head_dim = self.hidden_dim // self.n_heads
        self.n_timescales = int(n_timescales)
        self.max_staleness_days = float(max_staleness_days)
        self.max_log_precision = float(max_log_precision)
        self.use_staleness_kernel = bool(use_staleness_kernel)
        self.use_evidential_precision = bool(use_evidential_precision)
        self.use_macro_film = bool(use_macro_film)
        self.use_cross_modal_interactions = bool(use_cross_modal_interactions)
        self.mnar_placebo_shuffle = bool(mnar_placebo_shuffle)
        self.eps = float(eps)

        # MNAR availability query embeddings (named `*_embed` so Muon skips Newton-Schulz!)
        scale_emb = 0.05 / math.sqrt(float(self.hidden_dim))
        self.u_miss_embed = nn.Parameter(
            torch.randn(1, self.n_modalities, self.hidden_dim) * scale_emb
        )
        self.u_pres_embed = nn.Parameter(
            torch.randn(1, self.n_modalities, self.hidden_dim) * scale_emb
        )
        self.mod_type_embed = nn.Parameter(
            torch.randn(1, self.n_modalities, self.hidden_dim) * scale_emb
        )

        # Continuous multi-timescale staleness kernel
        self.staleness_kernel: ContinuousStalenessKernel | None = (
            ContinuousStalenessKernel(
                n_modalities=self.n_modalities,
                n_timescales=self.n_timescales,
                max_staleness_days=self.max_staleness_days,
            )
            if self.use_staleness_kernel
            else None
        )

        # QK-RMSNorm precision-weighted cross-modal attention
        self.q_norm = RMSNormSOTA(self.hidden_dim, eps=self.eps)
        self.core_kv_norm = RMSNormSOTA(self.hidden_dim, eps=self.eps)
        self.kv_norm = RMSNormSOTA(self.hidden_dim, eps=self.eps)
        self.q_proj = nn.Linear(self.hidden_dim, self.hidden_dim, bias=False)
        self.k_proj = nn.Linear(self.hidden_dim, self.hidden_dim, bias=False)
        self.v_proj = nn.Linear(self.hidden_dim, self.hidden_dim, bias=False)
        self.qk_q_norm = RMSNormSOTA(self.head_dim, eps=self.eps)
        self.qk_k_norm = RMSNormSOTA(self.head_dim, eps=self.eps)
        self.out_proj = nn.Linear(self.hidden_dim, self.hidden_dim, bias=False)
        self.out_norm = RMSNormSOTA(self.hidden_dim, eps=self.eps)

        # Evidential log-precision / reliability predictors (provably monotonic in freshness!)
        if self.use_evidential_precision:
            self.router_log_prec_content = nn.Linear(self.hidden_dim, 1)
            nn.init.normal_(
                self.router_log_prec_content.weight, std=0.05 / math.sqrt(float(self.hidden_dim))
            )
            nn.init.zeros_(self.router_log_prec_content.bias)
            # Strictly positive weights on multi-timescale decay basis & log_freshness ->
            # guarantees log_pi(age=0) > log_pi(age=60) for ALL parameter states!
            self.router_phi_pos_raw = nn.Parameter(
                torch.full(
                    (self.n_modalities, self.n_timescales), _inv_softplus(0.25), dtype=torch.float32
                )
            )
            self.router_freshness_scale_raw = nn.Parameter(
                torch.full((1, self.n_modalities), _inv_softplus(1.0), dtype=torch.float32)
            )
            self.router_mod_prec_bias = nn.Parameter(
                torch.zeros((1, self.n_modalities), dtype=torch.float32)
            )
            self.router_anchor_log_prec = nn.Parameter(torch.zeros((1, 1), dtype=torch.float32))
        else:
            self.router_log_prec_content = None
            self.router_phi_pos_raw = None
            self.router_freshness_scale_raw = None
            self.router_mod_prec_bias = None
            self.router_anchor_log_prec = None

        # Optional cross-modal confirmation & surprise-divergence block
        self.interaction_block: CrossModalContradictionAndConfirmationBlock | None = (
            CrossModalContradictionAndConfirmationBlock(
                self.hidden_dim,
                n_modalities=self.n_modalities,
                pairs=cross_modal_pairs,
                interaction_dim=interaction_dim,
                bilinear_rank=bilinear_rank,
                apply_macro_film=False,
                eps=self.eps,
            )
            if self.use_cross_modal_interactions
            else None
        )

        # Zero-init identity Macro / Regime FiLM conditioning (`gamma(macro) * fused + beta`)
        if self.use_macro_film:
            self.macro_norm = RMSNormSOTA(self.hidden_dim, eps=self.eps)
            self.macro_film = nn.Linear(self.hidden_dim, 2 * self.hidden_dim)
            nn.init.zeros_(self.macro_film.weight)
            nn.init.zeros_(self.macro_film.bias)
        else:
            self.macro_norm = None
            self.macro_film = None

        # Modality importance weights for missingness-confidence calibration (strictly positive)
        self.router_miss_imp_raw = nn.Parameter(
            torch.full((1, self.n_modalities), _inv_softplus(1.0), dtype=torch.float32)
        )
        self.router_conf_mix_logit = nn.Parameter(torch.zeros((), dtype=torch.float32))
        # Injects calibrated [confidence - 0.5, epist_dis] into fused representation ->
        # feeds epistemic reliability to downstream alpha/quantile heads with 0 dead params!
        self.conf_proj = nn.Linear(2, self.hidden_dim, bias=False)
        nn.init.normal_(self.conf_proj.weight, std=0.02 / math.sqrt(2.0))

    def forward(
        self,
        mod_tokens: torch.Tensor,
        mod_mask: torch.Tensor,
        core_emb: torch.Tensor,
        *,
        modality_age: torch.Tensor | None = None,
        mnar_placebo_shuffle: bool | None = None,
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Fuse `[N, M, D]` modalities + `core_emb [N, D]` -> `(fused [N, D], diag)`."""
        if mod_tokens.ndim != 3 or mod_tokens.shape[1] != self.n_modalities:
            raise ValueError(
                f"mod_tokens must have shape [N, {self.n_modalities}, {self.hidden_dim}]; "
                f"got {tuple(mod_tokens.shape)}"
            )
        n_assets = int(mod_tokens.shape[0])
        device, orig_dtype = mod_tokens.device, mod_tokens.dtype
        calc_dt = _calc_dtype(orig_dtype)
        use_placebo = (
            self.mnar_placebo_shuffle
            if mnar_placebo_shuffle is None
            else bool(mnar_placebo_shuffle)
        )

        if n_assets == 0:
            z_nd = torch.empty((0, self.hidden_dim), device=device, dtype=orig_dtype)
            z_n = torch.empty((0,), device=device, dtype=orig_dtype)
            z_nm = torch.empty((0, self.n_modalities), device=device, dtype=orig_dtype)
            z_nmp1 = torch.empty((0, self.n_modalities + 1), device=device, dtype=orig_dtype)
            z_s = torch.zeros((), device=device, dtype=orig_dtype)
            return z_nd, dict(
                attn_weights=z_nmp1,
                log_precision=z_nm,
                precision=z_nm,
                freshness=z_nm,
                epistemic_disagreement=z_n,
                missingness_uncertainty=z_n,
                multimodal_epistemic_risk=z_n,
                multimodal_confidence=z_n,
                anchor_weight=z_s,
                present_mod_frac=z_s,
            )

        with _autocast_disabled(device):
            m_raw = _as_calc(mod_mask, device=device, dtype=calc_dt)
            tok_c = mod_tokens if orig_dtype == calc_dt else mod_tokens.to(dtype=calc_dt)
            tok_fin = torch.isfinite(tok_c).all(dim=-1)
            mask_bool = torch.isfinite(m_raw) & (m_raw > 0.5) & tok_fin  # [N, M]
            mask_f = mask_bool.to(dtype=calc_dt)
            mask_bool_3d = mask_bool.unsqueeze(-1)

            core_raw = _as_calc(core_emb, device=device, dtype=calc_dt)
            core_c = torch.where(torch.isfinite(core_raw), core_raw, 0.0)

            # Bit-exact pre-isolation BEFORE any linear/norm op (scalar 0.0 -> 0 temp alloc)
            clean_tok = torch.where(mask_bool_3d, tok_c, 0.0)

            # 1) Continuous staleness kernel
            if self.staleness_kernel is not None:
                k_out = self.staleness_kernel(modality_age, mask_f)
                decay_basis = _as_calc(k_out["decay_basis"], device=device, dtype=calc_dt)
                freshness = _as_calc(k_out["freshness"], device=device, dtype=calc_dt)
                log_freshness = _as_calc(k_out["log_freshness"], device=device, dtype=calc_dt)
            else:
                decay_basis = mask_f.unsqueeze(-1).expand(
                    n_assets, self.n_modalities, self.n_timescales
                )
                freshness = mask_f
                log_freshness = torch.zeros(
                    (n_assets, self.n_modalities), device=device, dtype=calc_dt
                )

            # 2) MNAR availability query (with optional matched placebo control)
            if use_placebo and n_assets > 1:
                perm = torch.randperm(n_assets, device=device, generator=generator)
                mnar_mask = mask_bool[perm]
            else:
                mnar_mask = mask_bool
            mnar_f = mnar_mask.to(dtype=calc_dt).unsqueeze(-1)
            u_miss_c = _as_calc(self.u_miss_embed, device=device, dtype=calc_dt)
            u_pres_c = _as_calc(self.u_pres_embed, device=device, dtype=calc_dt)
            mnar_delta = ((1.0 - mnar_f) * u_miss_c + mnar_f * u_pres_c).sum(dim=1)
            q_i = self.q_norm(core_c + mnar_delta)  # [N, D]

            # 3) Value/Key sequence: [always-present core anchor, M modalities]
            anchor_tok = self.core_kv_norm(core_c).unsqueeze(1)  # [N, 1, D]
            mod_normed = self.kv_norm(clean_tok)
            mod_typed = torch.where(
                mask_bool_3d,
                mod_normed + _as_calc(self.mod_type_embed, device=device, dtype=calc_dt),
                0.0,
            )
            kv_seq = torch.cat([anchor_tok, mod_typed], dim=1)  # [N, M+1, D]
            kv_mask = F.pad(mask_bool, (1, 0), value=True)  # [N, M+1], 0 extra alloc
            m_plus_1 = self.n_modalities + 1

            # 4) Calibrated bounded log-precision `log pi_m(x_m, age_m)` (strictly `-inf` absent)
            if (
                self.use_evidential_precision
                and self.router_log_prec_content is not None
                and self.router_phi_pos_raw is not None
                and self.router_freshness_scale_raw is not None
                and self.router_mod_prec_bias is not None
                and self.router_anchor_log_prec is not None
            ):
                lp_content_raw = _linear_calc(
                    mod_normed, self.router_log_prec_content, device=device, dtype=calc_dt
                ).squeeze(-1)  # [N, M]
                lp_bias = _as_calc(self.router_mod_prec_bias, device=device, dtype=calc_dt)
                cap = self.max_log_precision
                lp_content = cap * torch.tanh((lp_content_raw + lp_bias) / cap)

                # Positive weights on decay_basis & log_freshness -> provable monotonicity
                phi_w = F.softplus(
                    _as_calc(self.router_phi_pos_raw, device=device, dtype=calc_dt)
                )  # [M, K]
                phi_bonus = ((decay_basis - 1.0) * phi_w.unsqueeze(0)).sum(dim=-1)
                f_scale = (
                    F.softplus(
                        _as_calc(self.router_freshness_scale_raw, device=device, dtype=calc_dt)
                    )
                    + 0.5
                )  # strictly > 0.5
                lp_raw = (lp_content + phi_bonus + f_scale * log_freshness).clamp(-20.0, cap)
                lp_present = torch.where(mask_bool, lp_raw, 0.0)
                log_prec_masked = torch.where(mask_bool, lp_present, float("-inf"))
                prec_val = torch.where(mask_bool, torch.exp(lp_present), 0.0)
                anchor_lp = cap * torch.tanh(
                    _as_calc(self.router_anchor_log_prec, device=device, dtype=calc_dt) / cap
                ).expand(n_assets, 1)
                kv_log_prec = torch.cat([anchor_lp, lp_present], dim=1)  # [N, M+1]
            else:
                log_prec_masked = torch.where(mask_bool, torch.zeros_like(mask_f), float("-inf"))
                prec_val = mask_f
                kv_log_prec = torch.zeros((n_assets, m_plus_1), device=device, dtype=calc_dt)

            # 5) Precision-weighted QK-RMSNorm cross-modal attention
            q_lin = _linear_calc(q_i, self.q_proj, device=device, dtype=calc_dt)
            k_lin = _linear_calc(kv_seq, self.k_proj, device=device, dtype=calc_dt)
            v_lin = _linear_calc(kv_seq, self.v_proj, device=device, dtype=calc_dt)

            # Defense in depth: zero keys/values on absent modality positions (scalar 0.0)
            kv_col = kv_mask.unsqueeze(-1)
            k_lin = torch.where(kv_col, k_lin, 0.0)
            v_lin = torch.where(kv_col, v_lin, 0.0)

            q_h = self.qk_q_norm(
                q_lin.view(n_assets, 1, self.n_heads, self.head_dim).transpose(1, 2)
            )
            k_h = self.qk_k_norm(
                k_lin.view(n_assets, m_plus_1, self.n_heads, self.head_dim).transpose(1, 2)
            )
            v_h = v_lin.view(n_assets, m_plus_1, self.n_heads, self.head_dim).transpose(1, 2)

            inv_scale = 1.0 / math.sqrt(float(self.head_dim))
            logits = torch.matmul(q_h, k_h.transpose(-1, -2)) * inv_scale
            logits = logits + kv_log_prec.view(n_assets, 1, 1, m_plus_1)

            kv_m4 = kv_mask.view(n_assets, 1, 1, m_plus_1)
            attn = _stable_masked_softmax(logits, kv_m4, dim=-1)  # [N, H, 1, M+1]
            ctx = (
                torch.matmul(attn, v_h).transpose(1, 2).contiguous().view(n_assets, self.hidden_dim)
            )
            delta_attn = _linear_calc(ctx, self.out_proj, device=device, dtype=calc_dt)
            fused_c = self.out_norm(q_i + delta_attn)

            # 6) Optional cross-modal confirmation & contradiction/surprise divergence block
            inter_diag: dict[str, torch.Tensor] = {}
            mean_pair_contra: torch.Tensor | None = None
            if self.interaction_block is not None:
                inter_delta, inter_diag = self.interaction_block(clean_tok, mask_f, fused_in=None)
                fused_c = self.out_norm(
                    fused_c + _as_calc(inter_delta, device=device, dtype=calc_dt)
                )
                mean_pair_contra = _as_calc(
                    inter_diag["mean_contradiction"], device=device, dtype=calc_dt
                )

            # 7) Calibrated Multimodal Epistemic Disagreement & Missingness Confidence Scalar
            v_mods = v_lin[:, 1:, :]  # [N, M, D]
            v_unit = torch.where(mask_bool_3d, _safe_l2_normalize(v_mods, eps=self.eps), 0.0)
            present_cnt = mask_f.sum(dim=-1)  # [N]
            has_two = present_cnt >= 1.5
            prec_sum = prec_val.sum(dim=-1, keepdim=True).clamp_min(1e-8)
            prec_w = torch.where(mask_bool, prec_val / prec_sum, 0.0)  # [N, M]
            v_bar = _safe_l2_normalize(
                (v_unit * prec_w.unsqueeze(-1)).sum(dim=1), eps=self.eps
            )  # [N, D]
            cos_to_bar = (v_unit * v_bar.unsqueeze(1)).sum(dim=-1).clamp(-1.0, 1.0)
            ang_disp = (prec_w * (0.5 * (1.0 - cos_to_bar))).sum(dim=-1)
            ang_disp = torch.where(has_two, ang_disp, 0.0)
            if mean_pair_contra is not None:
                epist_dis = (0.5 * ang_disp + 0.5 * mean_pair_contra).clamp(0.0, 1.0)
            else:
                epist_dis = ang_disp.clamp(0.0, 1.0)

            imp_w = (
                F.softplus(_as_calc(self.router_miss_imp_raw, device=device, dtype=calc_dt)) + 0.1
            )
            imp_tot = imp_w.sum(dim=-1).clamp_min(1e-6)
            eff_cov = ((imp_w * freshness * mask_f).sum(dim=-1) / imp_tot).clamp(0.0, 1.0)
            miss_unc = (1.0 - eff_cov).clamp(0.0, 1.0)

            # Conditional noisy-OR evidential risk: missingness NEVER inflates confidence,
            # while inter-modal contradiction strictly reduces confidence at equal coverage!
            alpha_dis = 0.40 * torch.sigmoid(
                _as_calc(self.router_conf_mix_logit, device=device, dtype=calc_dt)
            )
            confidence = (eff_cov * (1.0 - alpha_dis * epist_dis)).clamp(0.0, 1.0)
            epist_risk = (1.0 - confidence).clamp(0.0, 1.0)

            # Inject calibrated epistemic confidence & disagreement before Macro FiLM
            conf_feat = torch.stack([confidence - 0.5, epist_dis], dim=-1)  # [N, 2]
            fused_c = fused_c + _linear_calc(
                conf_feat, self.conf_proj, device=device, dtype=calc_dt
            )

            # 8) Zero-init identity Macro / Regime FiLM conditioning
            if self.use_macro_film and self.macro_film is not None and self.macro_norm is not None:
                macro_ok = mask_bool[:, MACRO_IDX].unsqueeze(-1)
                m_clean = torch.where(macro_ok, clean_tok[:, MACRO_IDX], 0.0)
                film_raw = _linear_calc(
                    self.macro_norm(m_clean), self.macro_film, device=device, dtype=calc_dt
                )
                dg, db = film_raw.chunk(2, dim=-1)
                gamma = torch.where(macro_ok, 1.0 + 0.5 * torch.tanh(dg), 1.0)
                beta = torch.where(macro_ok, 0.5 * torch.tanh(db), 0.0)
                fused_c = gamma * fused_c + beta

            attn_mean = attn.detach().mean(dim=1).squeeze(1)  # [N, M+1]

        diag: dict[str, torch.Tensor] = dict(
            attn_weights=attn_mean.to(dtype=orig_dtype),
            log_precision=log_prec_masked.to(dtype=orig_dtype),
            precision=prec_val.to(dtype=orig_dtype),
            freshness=freshness.to(dtype=orig_dtype),
            epistemic_disagreement=epist_dis.to(dtype=orig_dtype),
            missingness_uncertainty=miss_unc.to(dtype=orig_dtype),
            multimodal_epistemic_risk=epist_risk.to(dtype=orig_dtype),
            multimodal_confidence=confidence.to(dtype=orig_dtype),
            anchor_weight=attn_mean[:, 0].mean().to(dtype=orig_dtype),
            present_mod_frac=mask_f.mean().to(dtype=orig_dtype),
        )
        for ik, iv in inter_diag.items():
            diag[ik] = iv
        return fused_c.to(dtype=orig_dtype), diag


# ---------------------------------------------------------------------------
# 4. CausalCrossModalContrastiveAligner (`L_cm_align` — Zero Inference Cost!)
# ---------------------------------------------------------------------------


class CausalCrossModalContrastiveAligner(nn.Module):
    """Cross-sectional symmetric InfoNCE + Barlow Twins + Modality-Dropout Consistency Loss.

    Strictly causal within-session (`0` lookahead), strictly masked to dual-observed assets
    (`mask_fast & mask_slow`), zero-sync safe skip (`0.0` exact, `0` NaNs) when `< 2` dual-observed
    assets exist (e.g. `CN_2013`), and zero inference overhead in `eval()`.
    """

    def __init__(
        self,
        hidden_dim: int,
        *,
        proj_dim: int | None = None,
        fast_indices: tuple[int, ...] = FAST_VIEW_INDICES,
        slow_indices: tuple[int, ...] = SLOW_VIEW_INDICES,
        temperature: float = 0.15,
        barlow_lambda: float = 5e-3,
        w_infonce: float = 1.0,
        w_barlow: float = 0.5,
        w_drop_cons: float = 0.5,
        cm_align_weight: float = 0.03,
        max_nce_assets: int = 512,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        if hidden_dim < 4:
            raise ValueError(f"hidden_dim must be >= 4; got {hidden_dim}")
        resolved_proj = int(proj_dim) if proj_dim is not None else max(16, hidden_dim // 2)
        if resolved_proj < 2:
            raise ValueError(f"proj_dim must be >= 2; got {resolved_proj}")
        if temperature <= 0.0:
            raise ValueError("temperature must be > 0")
        if cm_align_weight < 0.0:
            raise ValueError("cm_align_weight must be >= 0")

        self.hidden_dim = int(hidden_dim)
        self.proj_dim = resolved_proj
        self.temperature = float(temperature)
        self.barlow_lambda = float(barlow_lambda)
        self.w_infonce = float(w_infonce)
        self.w_barlow = float(w_barlow)
        self.w_drop_cons = float(w_drop_cons)
        self.cm_align_weight = float(cm_align_weight)
        self.max_nce_assets = max(8, int(max_nce_assets))
        self.eps = float(eps)

        self.register_buffer("fast_idx", torch.tensor(fast_indices, dtype=torch.long))
        self.register_buffer("slow_idx", torch.tensor(slow_indices, dtype=torch.long))
        self.register_buffer("off_diag_mask", 1.0 - torch.eye(self.proj_dim, dtype=torch.float32))

        self.proj_fast = nn.Sequential(
            RMSNormSOTA(self.hidden_dim, eps=self.eps),
            nn.Linear(self.hidden_dim, self.proj_dim),
            nn.SiLU(),
            nn.Linear(self.proj_dim, self.proj_dim),
        )
        self.proj_slow = nn.Sequential(
            RMSNormSOTA(self.hidden_dim, eps=self.eps),
            nn.Linear(self.hidden_dim, self.proj_dim),
            nn.SiLU(),
            nn.Linear(self.proj_dim, self.proj_dim),
        )
        for proj in (self.proj_fast, self.proj_slow):
            nn.init.kaiming_normal_(proj[1].weight, nonlinearity="relu")
            nn.init.zeros_(proj[1].bias)
            nn.init.orthogonal_(proj[3].weight, gain=math.sqrt(2.0))
            nn.init.zeros_(proj[3].bias)

    @staticmethod
    def sample_dropped_mask(
        mod_mask: torch.Tensor,
        *,
        drop_prob: float = 0.35,
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Randomly drop auxiliary modalities `1..M-1` while keeping `prices` (`col 0`) alive."""
        n_assets, n_mod = int(mod_mask.shape[0]), int(mod_mask.shape[1])
        device, dtype = mod_mask.device, mod_mask.dtype
        if n_assets == 0 or n_mod <= 1 or drop_prob <= 0.0:
            return mod_mask, torch.zeros((n_assets,), device=device, dtype=torch.bool)
        m_bool = torch.isfinite(mod_mask) & (mod_mask > 0.5)
        rand = torch.rand(
            (n_assets, n_mod - 1), device=device, dtype=torch.float32, generator=generator
        )
        keep_aux = rand >= float(drop_prob)
        keep_all = torch.cat(
            [torch.ones((n_assets, 1), device=device, dtype=torch.bool), keep_aux], dim=1
        )
        dropped_bool = m_bool & keep_all
        # Rows where at least one originally present auxiliary modality was actually dropped
        did_drop = (m_bool[:, 1:] & (~keep_aux)).any(dim=-1)
        return dropped_bool.to(dtype=dtype), did_drop

    def compute_dropout_consistency_loss(
        self,
        h_full: torch.Tensor,
        h_drop: torch.Tensor,
        dropped_row_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Distill full-modality teacher (`sg(h_full)`) into dropped-modality view `h_drop`."""
        n_assets = int(h_full.shape[0])
        device = h_full.device
        calc_dt = _calc_dtype(h_full.dtype)
        if n_assets == 0:
            return torch.zeros((), device=device, dtype=calc_dt)

        with _autocast_disabled(device):
            tgt = h_full.detach().to(dtype=calc_dt)
            stu = h_drop.to(device=device, dtype=calc_dt)
            m_b = (
                dropped_row_mask.to(device=device, dtype=torch.bool).reshape(n_assets)
                & torch.isfinite(tgt).all(dim=-1)
                & torch.isfinite(stu).all(dim=-1)
            )
            zeros_d = torch.zeros_like(stu)
            tgt_s = torch.where(m_b.unsqueeze(-1), tgt, zeros_d)
            stu_s = torch.where(m_b.unsqueeze(-1), stu, zeros_d)

            tgt_u = _safe_l2_normalize(tgt_s, eps=self.eps)
            stu_u = _safe_l2_normalize(stu_s, eps=self.eps)
            cos_loss = (1.0 - (tgt_u * stu_u).sum(dim=-1).clamp(-1.0, 1.0)).clamp_min(0.0)
            mse_loss = (stu_u - tgt_u).pow(2).mean(dim=-1)
            per_row = 0.5 * cos_loss + 0.5 * mse_loss

            w = m_b.to(dtype=calc_dt)
            cnt = w.sum()
            return torch.where(
                cnt > 0.5,
                (per_row * w).sum() / cnt.clamp_min(1.0),
                torch.zeros((), device=device, dtype=calc_dt),
            )

    def _run_proj(
        self,
        proj: nn.Sequential,
        x: torch.Tensor,
        *,
        device: torch.device,
        calc_dt: torch.dtype,
    ) -> torch.Tensor:
        h = proj[0](x)
        h = F.silu(_linear_calc(h, proj[1], device=device, dtype=calc_dt))
        return _linear_calc(h, proj[3], device=device, dtype=calc_dt)

    def compute_alignment_loss(
        self,
        mod_tokens: torch.Tensor,
        mod_mask: torch.Tensor,
        *,
        generator: torch.Generator | None = None,
    ) -> dict[str, torch.Tensor]:
        """Compute strictly dual-masked symmetric InfoNCE + Barlow Twins within session `t`.

        When `N > max_nce_assets`, prioritizes genuinely dual-observed assets via zero-sync
        randomized `torch.topk` (`rand + 2 * dual_bool`), ensuring unbiased full-universe coverage
        across epochs and zero starvation of off-stride dual-observed assets!
        """
        n_assets = int(mod_tokens.shape[0])
        device = mod_tokens.device
        calc_dt = _calc_dtype(mod_tokens.dtype)
        z0 = torch.zeros((), device=device, dtype=calc_dt)

        if n_assets < 2:
            return dict(
                loss_infonce=z0,
                loss_barlow=z0,
                dual_observed_frac=z0,
            )

        with _autocast_disabled(device):
            m_raw = mod_mask.to(device=device, dtype=calc_dt)
            tok_c = mod_tokens.to(dtype=calc_dt)
            tok_fin = torch.isfinite(tok_c).all(dim=-1)
            mask_bool = torch.isfinite(m_raw) & (m_raw > 0.5) & tok_fin
            mask_f = mask_bool.to(dtype=calc_dt)

            f_idx = self.fast_idx.to(device=device)
            s_idx = self.slow_idx.to(device=device)
            mf_all = mask_f[:, f_idx]
            ms_all = mask_f[:, s_idx]
            cnt_f_all = mf_all.sum(dim=-1, keepdim=True)
            cnt_s_all = ms_all.sum(dim=-1, keepdim=True)

            # Strict dual-observed mask over ALL N assets first (`O(N)`, 0 host-syncs!)
            dual_all = (cnt_f_all.squeeze(-1) > 0.5) & (cnt_s_all.squeeze(-1) > 0.5)
            dual_frac = dual_all.to(dtype=calc_dt).mean()

            # Bounded O(min(N, max_nce_assets)^2): unbiased dual-prioritized random topk!
            if n_assets > self.max_nce_assets:
                score = torch.rand(
                    (n_assets,), device=device, dtype=torch.float32, generator=generator
                ) + 2.0 * dual_all.to(dtype=torch.float32)
                idx = torch.topk(score, k=self.max_nce_assets, largest=True, sorted=False).indices
                tok_c = tok_c[idx]
                mask_bool = mask_bool[idx]
                mf = mf_all[idx]
                ms = ms_all[idx]
                cnt_f = cnt_f_all[idx]
                cnt_s = cnt_s_all[idx]
                dual_bool = dual_all[idx]
            else:
                mf = mf_all
                ms = ms_all
                cnt_f = cnt_f_all
                cnt_s = cnt_s_all
                dual_bool = dual_all

            n_sub = int(tok_c.shape[0])
            dual_f = dual_bool.to(dtype=calc_dt)
            n_dual = dual_f.sum()
            has_dual = n_dual >= 1.5
            has_dual_f = has_dual.to(dtype=calc_dt)

            # Pre-isolate ALL tokens strictly by `dual_bool` BEFORE pooling & projection!
            clean_tok = torch.where(
                (mask_bool & dual_bool.unsqueeze(-1)).unsqueeze(-1),
                tok_c,
                torch.zeros_like(tok_c),
            )
            pool_fast = (clean_tok[:, f_idx, :] * mf.unsqueeze(-1)).sum(dim=1) / cnt_f.clamp_min(
                1.0
            )
            pool_slow = (clean_tok[:, s_idx, :] * ms.unsqueeze(-1)).sum(dim=1) / cnt_s.clamp_min(
                1.0
            )

            zf_raw = self._run_proj(self.proj_fast, pool_fast, device=device, calc_dt=calc_dt)
            zs_raw = self._run_proj(self.proj_slow, pool_slow, device=device, calc_dt=calc_dt)
            zeros_p = torch.zeros_like(zf_raw)
            zf = torch.where(dual_bool.unsqueeze(-1), zf_raw, zeros_p)
            zs = torch.where(dual_bool.unsqueeze(-1), zs_raw, zeros_p)

            # 1) Cross-sectional symmetric masked InfoNCE (0 `.nonzero()`, 0 host-syncs!)
            zf_u = torch.where(
                dual_bool.unsqueeze(-1), _safe_l2_normalize(zf, eps=self.eps), zeros_p
            )
            zs_u = torch.where(
                dual_bool.unsqueeze(-1), _safe_l2_normalize(zs, eps=self.eps), zeros_p
            )
            sim = ((zf_u @ zs_u.T) / self.temperature).clamp(-30.0, 30.0)  # [N_sub, N_sub]

            def _masked_row_nce(logits_mat: torch.Tensor) -> torch.Tensor:
                col_ok = dual_bool.unsqueeze(0).expand(n_sub, n_sub)
                neg_inf = torch.full_like(logits_mat, float("-inf"))
                raw_max = torch.where(col_ok, logits_mat, neg_inf).max(dim=-1, keepdim=True).values
                safe_max = torch.where(has_dual, raw_max, torch.zeros_like(raw_max))
                shifted = torch.where(col_ok, logits_mat - safe_max, torch.zeros_like(logits_mat))
                exp_s = torch.where(col_ok, torch.exp(shifted), torch.zeros_like(logits_mat))
                log_denom = torch.log(exp_s.sum(dim=-1).clamp_min(1e-12))
                pos_shifted = torch.diagonal(logits_mat) - safe_max.squeeze(-1)
                row_nce = torch.where(
                    dual_bool, (log_denom - pos_shifted).clamp_min(0.0), torch.zeros_like(log_denom)
                )
                return has_dual_f * (row_nce * dual_f).sum() / n_dual.clamp_min(1.0)

            loss_infonce = 0.5 * (_masked_row_nce(sim) + _masked_row_nce(sim.T))

            # 2) Masked Barlow-Twins redundancy reduction (two-pass centered variance!)
            w_col = dual_f.unsqueeze(-1)
            mu_f = (zf * w_col).sum(dim=0, keepdim=True) / n_dual.clamp_min(1.0)
            mu_s = (zs * w_col).sum(dim=0, keepdim=True) / n_dual.clamp_min(1.0)
            zfc = torch.where(dual_bool.unsqueeze(-1), zf - mu_f, zeros_p)
            zsc = torch.where(dual_bool.unsqueeze(-1), zs - mu_s, zeros_p)
            denom_var = (n_dual - 1.0).clamp_min(1.0)
            std_f = torch.sqrt((zfc.pow(2).sum(dim=0) / denom_var) + 1e-4)
            std_s = torch.sqrt((zsc.pow(2).sum(dim=0) / denom_var) + 1e-4)
            zfn = zfc / std_f.unsqueeze(0)
            zsn = zsc / std_s.unsqueeze(0)
            cc = (zfn.T @ zsn) / denom_var
            off_m = self.off_diag_mask.to(device=device, dtype=calc_dt)
            on_diag = (torch.diagonal(cc) - 1.0).pow(2).mean()
            n_off = float(max(self.proj_dim * (self.proj_dim - 1), 1))
            off_diag = (cc * off_m).pow(2).sum() / n_off
            loss_barlow = has_dual_f * (on_diag + self.barlow_lambda * off_diag)

        return dict(
            loss_infonce=loss_infonce,
            loss_barlow=loss_barlow,
            dual_observed_frac=dual_frac,
        )

    def forward(
        self,
        mod_tokens: torch.Tensor,
        mod_mask: torch.Tensor,
        *,
        h_full: torch.Tensor | None = None,
        h_drop: torch.Tensor | None = None,
        dropped_row_mask: torch.Tensor | None = None,
        compute_loss: bool | None = None,
        generator: torch.Generator | None = None,
    ) -> dict[str, torch.Tensor]:
        """Compute full `L_cm_align` (skipped cleanly with 0 cost during `eval()`)."""
        device = mod_tokens.device
        calc_dt = _calc_dtype(mod_tokens.dtype)
        active = self.training if compute_loss is None else bool(compute_loss)
        z0 = torch.zeros((), device=device, dtype=calc_dt)
        if not active or self.cm_align_weight <= 0.0:
            return dict(
                total=z0,
                loss_infonce=z0,
                loss_barlow=z0,
                loss_drop_cons=z0,
                dual_observed_frac=z0,
                aligner_active=z0,
            )

        al = self.compute_alignment_loss(mod_tokens, mod_mask, generator=generator)
        if h_full is not None and h_drop is not None and dropped_row_mask is not None:
            l_drop = self.compute_dropout_consistency_loss(h_full, h_drop, dropped_row_mask)
        else:
            l_drop = z0

        raw_total = (
            self.w_infonce * al["loss_infonce"]
            + self.w_barlow * al["loss_barlow"]
            + self.w_drop_cons * l_drop
        )
        total = self.cm_align_weight * raw_total
        return dict(
            total=total,
            loss_infonce=al["loss_infonce"],
            loss_barlow=al["loss_barlow"],
            loss_drop_cons=l_drop,
            dual_observed_frac=al["dual_observed_frac"],
            aligner_active=torch.ones((), device=device, dtype=calc_dt),
        )


# ---------------------------------------------------------------------------
# 5. Unified MultimodalFrontierModule & Non-Invasive 5-Family Adapter
# ---------------------------------------------------------------------------


class MultimodalFrontierModule(nn.Module):
    """Unified Frontier Multimodal Fusion + Cross-Modal Interactions + Contrastive Aligner."""

    def __init__(self, config: MultimodalFrontierConfig) -> None:
        super().__init__()
        self.config = config
        self.fusion = EvidentialPrecisionMultimodalFusion(
            hidden_dim=config.hidden_dim,
            n_modalities=config.n_modalities,
            n_heads=config.n_heads,
            n_timescales=config.n_timescales,
            max_staleness_days=config.max_staleness_days,
            max_log_precision=config.max_log_precision,
            use_staleness_kernel=config.use_staleness_kernel,
            use_evidential_precision=config.use_evidential_precision,
            use_macro_film=config.use_macro_film,
            use_cross_modal_interactions=config.use_cross_modal_interactions,
            cross_modal_pairs=config.cross_modal_pairs,
            interaction_dim=config.interaction_dim,
            bilinear_rank=config.bilinear_rank,
            mnar_placebo_shuffle=config.mnar_placebo_shuffle,
            eps=config.eps,
        )
        self.aligner: CausalCrossModalContrastiveAligner | None = (
            CausalCrossModalContrastiveAligner(
                hidden_dim=config.hidden_dim,
                proj_dim=config.cm_align_proj_dim,
                temperature=config.cm_align_temperature,
                barlow_lambda=config.cm_align_barlow_lambda,
                w_infonce=config.cm_align_w_infonce,
                w_barlow=config.cm_align_w_barlow,
                w_drop_cons=(
                    config.cm_align_w_drop_cons if config.use_modality_dropout_consistency else 0.0
                ),
                cm_align_weight=config.cm_align_weight,
                max_nce_assets=config.max_nce_assets,
                eps=config.eps,
            )
            if (config.use_contrastive_aligner or config.use_modality_dropout_consistency)
            else None
        )

    def forward(
        self,
        mod_tokens: torch.Tensor,
        mod_mask: torch.Tensor,
        core_emb: torch.Tensor,
        *,
        modality_age: torch.Tensor | None = None,
        align_mod_tokens: torch.Tensor | None = None,
        run_aligner: bool | None = None,
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Fuse 5 modalities + compute optional training-only `L_cm_align` (0 inference cost).

        When upstream cross-modal mixing (e.g., `HolographicBrain3L` on F2/F3) precedes fusion,
        pass the pre-mixing disjoint `align_mod_tokens` so `L_cm_align` (InfoNCE/Barlow) and
        `Modality-Dropout Consistency` (`h_drop`) suffer ZERO cross-modal shortcut leakage while
        main `fused` keeps the upstream mixing module 100% live with full gradients.
        """
        fused, diag = self.fusion(
            mod_tokens,
            mod_mask,
            core_emb,
            modality_age=modality_age,
            generator=generator,
        )

        device = fused.device
        calc_dt = _calc_dtype(fused.dtype)
        do_align = (
            self.aligner is not None
            and (self.training if run_aligner is None else bool(run_aligner))
            and int(mod_tokens.shape[0]) > 0
        )

        if do_align and self.aligner is not None:
            disjoint_tok = align_mod_tokens if align_mod_tokens is not None else mod_tokens
            h_drop: torch.Tensor | None = None
            did_drop: torch.Tensor | None = None
            if (
                self.config.use_modality_dropout_consistency
                and self.config.cm_align_drop_prob > 0.0
            ):
                dropped_mask, did_drop = self.aligner.sample_dropped_mask(
                    mod_mask,
                    drop_prob=self.config.cm_align_drop_prob,
                    generator=generator,
                )
                h_drop, _ = self.fusion(
                    disjoint_tok,
                    dropped_mask,
                    core_emb,
                    modality_age=modality_age,
                    mnar_placebo_shuffle=False,
                )
            al_out = self.aligner(
                disjoint_tok,
                mod_mask,
                h_full=fused,
                h_drop=h_drop,
                dropped_row_mask=did_drop,
                compute_loss=True,
                generator=generator,
            )
            diag["cm_align_loss"] = al_out["total"]
            diag["loss_infonce"] = al_out["loss_infonce"]
            diag["loss_barlow"] = al_out["loss_barlow"]
            diag["loss_drop_cons"] = al_out["loss_drop_cons"]
            diag["dual_observed_frac"] = al_out["dual_observed_frac"]
            diag["aligner_active"] = al_out["aligner_active"]
        else:
            z0 = torch.zeros((), device=device, dtype=calc_dt)
            diag["cm_align_loss"] = z0
            diag["loss_infonce"] = z0
            diag["loss_barlow"] = z0
            diag["loss_drop_cons"] = z0
            diag["dual_observed_frac"] = z0
            diag["aligner_active"] = z0

        return fused, diag


# ---------------------------------------------------------------------------
# Non-Invasive Shims & 5-Family Attachment (`F1`, `F2`, `F3`, `F4`, `3-Mem`)
# ---------------------------------------------------------------------------


@dataclass
class MultimodalFrontierAttachmentHandle:
    """Handle returned by `attach_multimodal_frontier_to_model` with reversible `.detach()`."""

    model: nn.Module
    family: str
    arm: str
    config: MultimodalFrontierConfig
    base_params: int
    frontier_params: int
    added_params: int
    total_params: int
    param_overhead_pct: float
    frontier_module: MultimodalFrontierModule
    slot_encoders: dict[str, ObservedSlotEncoder]
    _detach_fn: Callable[[], None]
    _detached: bool = False

    def detach(self) -> None:
        """Restore the wrapped model to its exact pre-attachment structure & parameter count."""
        if not self._detached:
            self._detach_fn()
            self._detached = True


def _sanitize_batch_modalities(
    batch: dict[str, torch.Tensor],
    *,
    max_staleness_days: float,
) -> dict[str, torch.Tensor]:
    """Create a shallow batch copy with strictly masked finite `modality_mask` & `modality_age`."""
    prices = batch["prices"]
    n_assets = int(prices.shape[0])
    device, dtype = prices.device, prices.dtype
    out = dict(batch)

    raw_mask = batch.get("modality_mask")
    if raw_mask is None:
        mask = torch.ones((n_assets, 5), device=device, dtype=dtype)
    else:
        rm = raw_mask.to(device=device, dtype=dtype)
        mask = torch.where(torch.isfinite(rm), rm.clamp(0.0, 1.0), torch.zeros_like(rm))
    mask_bool = mask > 0.5
    out["modality_mask"] = mask

    raw_age = batch.get("modality_age")
    if isinstance(raw_age, torch.Tensor) and raw_age.shape[0] == n_assets:
        ag = raw_age.to(device=device, dtype=dtype)
        out["modality_age"] = torch.where(
            mask_bool & torch.isfinite(ag),
            ag.clamp(0.0, max_staleness_days),
            torch.zeros_like(ag),
        )
    return out


def _build_empty_session_output(
    model: nn.Module,
    *,
    device: torch.device,
    dtype: torch.dtype,
    state: dict[str, object] | None,
) -> dict[str, object]:
    """Exact shape-safe zero-asset (`N=0`) output dictionary for any MARS-TITAN family."""
    st = {} if state is None else dict(state)
    cfg = getattr(model, "config", None)
    n_h = len(getattr(cfg, "horizons", (1, 5, 10, 21, 42, 63)))
    n_q = len(getattr(cfg, "quantile_levels", (0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95)))
    d = int(getattr(cfg, "hidden_dim", 128))
    z_nh = torch.empty((0, n_h), device=device, dtype=dtype)
    z_nhq = torch.empty((0, n_h, n_q), device=device, dtype=dtype)
    z_nh3 = torch.empty((0, n_h, 3), device=device, dtype=dtype)
    z_nd = torch.empty((0, d), device=device, dtype=dtype)
    z_n = torch.empty((0,), device=device, dtype=dtype)
    z_s = torch.zeros((), device=device, dtype=dtype)
    empty_pred = dict(
        pred_return=z_nh,
        alpha=z_nh,
        factor_return=z_nh,
        quantiles=z_nhq,
        tb_logits=z_nh3,
        tb_probs=z_nh3,
        turn_logits=z_nh,
        turning_prob=z_nh,
        log_vol=z_nh,
        vol_pred=z_nh,
        epistemic_error=z_nh,
        hidden=z_nd,
    )
    energy = dict(
        total=z_s,
        per_asset=z_n,
        e_horizon=z_s,
        e_cdf_vol=z_s,
        e_cross_section=z_s,
        e_ood=z_s,
    )
    return dict(
        pred_return=z_nh,
        alpha=z_nh,
        factor_return=z_nh,
        quantiles=z_nhq,
        tb_logits=z_nh3,
        tb_probs=z_nh3,
        turn_logits=z_nh,
        turning_prob=z_nh,
        log_vol=z_nh,
        vol_pred=z_nh,
        epistemic_error=z_nh,
        final_hidden=z_nd,
        loop_outputs=[empty_pred],
        cycle_outputs=[empty_pred],
        energy=energy,
        diagnostics=dict(empty_session=z_s, multimodal_frontier=dict(empty_session=z_s)),
        agent_weights=None,
        state=st,
        multimodal_confidence=z_n,
        multimodal_epistemic_risk=z_n,
        cm_align_loss=z_s,
    )


def _attach_diag_to_output(
    out: dict[str, object],
    last_diag: dict[str, torch.Tensor] | None,
    *,
    device: torch.device,
    dtype: torch.dtype,
    n_assets: int,
) -> dict[str, object]:
    """Attach `cm_align_loss`, `multimodal_confidence`, `multimodal_epistemic_risk`, and diag."""
    if last_diag is not None:
        out["cm_align_loss"] = last_diag["cm_align_loss"]
        out["multimodal_confidence"] = last_diag["multimodal_confidence"]
        out["multimodal_epistemic_risk"] = last_diag["multimodal_epistemic_risk"]
        raw_diag = out.get("diagnostics")
        if isinstance(raw_diag, dict):
            raw_diag["multimodal_frontier"] = last_diag
    else:
        z_s = torch.zeros((), device=device, dtype=dtype)
        out.setdefault("cm_align_loss", z_s)
        out.setdefault("multimodal_confidence", torch.ones((n_assets,), device=device, dtype=dtype))
        out.setdefault(
            "multimodal_epistemic_risk", torch.zeros((n_assets,), device=device, dtype=dtype)
        )
    return out


def featurize_batch_preserving_slot_masks(
    featurizer: Any,
    batch: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    """Capture pre-imputation per-slot finite masks BEFORE `MissingnessResilientFeaturizer`."""
    if featurizer is None:
        return batch
    saved_masks: dict[str, torch.Tensor] = {}
    for mod_key, mask_key in (
        ("fundamentals", "fundamentals_obs_mask"),
        ("macro", "macro_obs_mask"),
        ("news", "news_obs_mask"),
        ("charts", "charts_obs_mask"),
    ):
        raw = batch.get(mod_key)
        if isinstance(raw, torch.Tensor):
            existing = batch.get(mask_key)
            fin = torch.isfinite(raw)
            if isinstance(existing, torch.Tensor) and existing.shape == raw.shape:
                fin = fin & torch.isfinite(existing) & (existing.to(device=raw.device) > 0.5)
            saved_masks[mask_key] = fin.to(dtype=raw.dtype)
    out = dict(featurizer.featurize_batch(batch))
    for mod_key, mask_key in (
        ("fundamentals", "fundamentals_obs_mask"),
        ("macro", "macro_obs_mask"),
        ("news", "news_obs_mask"),
        ("charts", "charts_obs_mask"),
    ):
        if (
            mask_key in saved_masks
            and mod_key in out
            and isinstance(out[mod_key], torch.Tensor)
            and out[mod_key].shape == saved_masks[mask_key].shape
        ):
            out[mask_key] = saved_masks[mask_key]
    return out


class _MMARRSConflictFusionShim(nn.Module):
    """Drop-in shim for `MMARRSTitan.conflict_fusion` powering F1 (`t15b`) & F3 (`v14c`)."""

    def __init__(
        self,
        frontier: MultimodalFrontierModule,
        fusion_proj: nn.Module,
        fusion_norm: nn.Module,
    ) -> None:
        super().__init__()
        # Non-owning refs: `model.mm_frontier_adapter` is the sole canonical owner of `frontier`
        object.__setattr__(self, "_frontier", frontier)
        object.__setattr__(self, "_orig_fusion_proj", fusion_proj)
        object.__setattr__(self, "_orig_fusion_norm", fusion_norm)
        self._pre3l_tokens: torch.Tensor | None = None
        self._last_diag: dict[str, torch.Tensor] | None = None

    def forward(
        self,
        mod_tokens: torch.Tensor,
        modality_mask: torch.Tensor,
        physics_emb: torch.Tensor,
        modality_age: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        proj = object.__getattribute__(self, "_orig_fusion_proj")
        norm = object.__getattribute__(self, "_orig_fusion_norm")
        frontier = object.__getattribute__(self, "_frontier")
        # Use pre-3L disjoint tokens for pure price+physics `core_anchor` & `L_cm_align`/`h_drop`,
        # while passing post-3L `mod_tokens` into main fusion so `holographic_3l` stays 100% live!
        pre_tok = self._pre3l_tokens if self._pre3l_tokens is not None else mod_tokens
        core_anchor = norm(proj(torch.cat([pre_tok[:, PRICE_IDX], physics_emb], dim=-1)))
        fused, diag = frontier(
            mod_tokens,
            modality_mask,
            core_anchor,
            modality_age=modality_age,
            align_mod_tokens=pre_tok,
        )
        self._last_diag = diag
        conflict_score = diag["multimodal_epistemic_risk"].unsqueeze(-1)
        return fused, conflict_score, diag


class _ContextEngineerFrontierShim(nn.Module):
    """Drop-in shim for F4 `TitansCognitiveCore.context_engineer` preserving working notes."""

    def __init__(
        self,
        frontier: MultimodalFrontierModule,
        orig_ce: nn.Module,
    ) -> None:
        super().__init__()
        # Non-owning ref to `model.mm_frontier_adapter`; own `base_ce` so notes stay in params()
        object.__setattr__(self, "_frontier", frontier)
        self.base_ce = orig_ce
        self._pre3l_tokens: torch.Tensor | None = None
        self._last_diag: dict[str, torch.Tensor] | None = None

    def __getattr__(self, name: str) -> Any:
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self._modules["base_ce"], name)

    def forward(
        self,
        mod_tokens: torch.Tensor,
        modality_mask: torch.Tensor,
        physics_emb: torch.Tensor,
        high_snr_context: torch.Tensor,
        modality_age: torch.Tensor | None = None,
        prev_notes: torch.Tensor | None = None,
        fm8_partition_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        ce = self.base_ce
        frontier = object.__getattribute__(self, "_frontier")
        device, dtype = mod_tokens.device, mod_tokens.dtype
        ctx_n = ce.ctx_norm(high_snr_context.to(device=device, dtype=dtype))
        ctx_emb = ce.ctx_embed(ctx_n)
        phys_t = physics_emb.to(device=device, dtype=dtype)
        pre_tok = self._pre3l_tokens if self._pre3l_tokens is not None else mod_tokens
        core_anchor = ce.fusion_norm(
            ce.fusion_proj(torch.cat([pre_tok[:, PRICE_IDX], phys_t, ctx_emb], dim=-1))
        )
        base_x, diag = frontier(
            mod_tokens,
            modality_mask,
            core_anchor,
            modality_age=modality_age,
            align_mod_tokens=pre_tok,
            run_aligner=(False if fm8_partition_ids is not None else None),
        )
        self._last_diag = diag

        # Preserve Anthropic persistent + scratchpad working memory notes exactly
        init_n = ce.init_notes.to(device=device, dtype=dtype)
        inv_sqrt_d = 1.0 / math.sqrt(float(ce.hidden_dim))
        decay = torch.sigmoid(ce.notes_decay_logit).to(device=device, dtype=dtype)
        gate = torch.sigmoid(ce.note_read_gate).to(device=device, dtype=dtype)
        salience_weights = diag["attn_weights"][:, 1 : 1 + ce.n_modalities].to(dtype=dtype)
        pruned_ratio = (salience_weights < ce.prune_threshold).to(dtype=dtype).mean()

        if fm8_partition_ids is not None:
            from .cognitive_core import _fm8_partitioned_cross_attn_pool
            from .granular_heads import _FM8_NUM_BUCKETS, _prepare_fm8_buckets

            n_rows = int(base_x.shape[0])
            init_b = init_n.unsqueeze(0).expand(_FM8_NUM_BUCKETS, -1, -1)
            if prev_notes is not None:
                prev_t = prev_notes.to(device=device, dtype=dtype)
                if prev_t.ndim == 3 and int(prev_t.shape[0]) == _FM8_NUM_BUCKETS:
                    n_p = min(ce.n_persistent_notes, ce.n_notes, int(prev_t.shape[1]))
                    prior_b = (
                        prev_t[:, : ce.n_notes, :]
                        if n_p >= ce.n_notes
                        else torch.cat([prev_t[:, :n_p, :], init_b[:, n_p:, :]], dim=1)
                    )
                else:
                    n_p = min(ce.n_persistent_notes, ce.n_notes, int(prev_t.shape[0]))
                    pr_2d = (
                        prev_t[: ce.n_notes]
                        if n_p >= ce.n_notes
                        else torch.cat([prev_t[:n_p], init_n[n_p:]], dim=0)
                    )
                    prior_b = pr_2d.unsqueeze(0).expand(_FM8_NUM_BUCKETS, -1, -1)
            else:
                prior_b = init_b
            if n_rows == 0:
                return base_x, salience_weights, pruned_ratio, prior_b

            _, vp, p_safe = _prepare_fm8_buckets(fm8_partition_ids, n_rows, device)
            q_notes_b = ce.note_q(
                ce.note_queries.to(device=device, dtype=dtype).unsqueeze(0) + prior_b
            )
            k_assets = ce.note_k(base_x)
            v_assets = ce.note_v(base_x)
            q_row = q_notes_b[p_safe]
            logits_nm = (q_row * k_assets.unsqueeze(1)).sum(dim=-1) * inv_sqrt_d
            u_b = _fm8_partitioned_cross_attn_pool(
                logits_nm, v_assets, p_safe=p_safe, vp=vp, num_buckets=_FM8_NUM_BUCKETS
            )
            fresh_b = ce.note_norm(u_b.to(dtype=dtype))
            context_notes_b = decay * prior_b + (1.0 - decay) * fresh_b

            cn_row = context_notes_b[p_safe]
            q_read = ce.read_q(base_x)
            k_read = ce.read_k(cn_row)
            v_read = ce.read_v(cn_row)
            read_attn = torch.softmax(
                (q_read.unsqueeze(1) * k_read).sum(dim=-1) * inv_sqrt_d, dim=-1
            )
            note_ctx = ce.read_out((read_attn.unsqueeze(-1) * v_read).sum(dim=1))
            compact_x = torch.where(
                vp.unsqueeze(-1), base_x + gate * note_ctx, torch.zeros_like(base_x)
            )
            return compact_x, salience_weights, pruned_ratio, context_notes_b

        if prev_notes is not None:
            prev_t = prev_notes.to(device=device, dtype=dtype)
            if prev_t.ndim == 3:
                prev_t = prev_t[0]
            n_p = min(ce.n_persistent_notes, ce.n_notes, int(prev_t.shape[0]))
            if n_p >= ce.n_notes:
                prior_notes = prev_t[: ce.n_notes]
            else:
                prior_notes = torch.cat([prev_t[:n_p], init_n[n_p:]], dim=0)
        else:
            prior_notes = init_n

        q_notes = ce.note_q(ce.note_queries.to(device=device, dtype=dtype) + prior_notes)
        k_assets = ce.note_k(base_x)
        v_assets = ce.note_v(base_x)
        note_attn = torch.softmax((q_notes @ k_assets.T) * inv_sqrt_d, dim=-1)
        fresh_notes = ce.note_norm(note_attn @ v_assets)
        context_notes = decay * prior_notes + (1.0 - decay) * fresh_notes

        q_read = ce.read_q(base_x)
        k_read = ce.read_k(context_notes)
        v_read = ce.read_v(context_notes)
        read_attn = torch.softmax((q_read @ k_read.T) * inv_sqrt_d, dim=-1)
        note_ctx = ce.read_out(read_attn @ v_read)
        compact_x = base_x + gate * note_ctx
        return compact_x, salience_weights, pruned_ratio, context_notes


class _F2FusionProjShim(nn.Module):
    """Drop-in shim for F2 `StandaloneHolographicBrainModel.fusion_proj`.

    Reconstructs exact post-`HolographicBrain3L` tokens (via `readback` hook) for main fusion
    while building a strictly aux-free `[pre3L_prices, phys_emb]` `core_anchor` and passing
    disjoint `pre3L_tokens` to `L_cm_align`/`h_drop`. Owns `base_fusion_norm` so outer
    `model.fusion_norm` can be swapped to `nn.Identity()` with zero double-normalization.
    """

    def __init__(
        self,
        frontier: MultimodalFrontierModule,
        orig_fusion_proj: nn.Module,
        orig_fusion_norm: nn.Module,
    ) -> None:
        super().__init__()
        # Non-owning ref to `model.mm_frontier_adapter`; own replaced proj & norm
        object.__setattr__(self, "_frontier", frontier)
        self.base_fusion_proj = orig_fusion_proj
        self.base_fusion_norm = orig_fusion_norm
        self._stash: tuple[torch.Tensor, torch.Tensor, torch.Tensor | None] | None = None
        self._post3l_readback: torch.Tensor | None = None
        self._last_diag: dict[str, torch.Tensor] | None = None

    def forward(self, cat_in: torch.Tensor) -> torch.Tensor:
        frontier = object.__getattribute__(self, "_frontier")
        if self._stash is None:
            return self.base_fusion_norm(self.base_fusion_proj(cat_in))
        pre_tokens, mod_mask, mod_age = self._stash
        d_model = int(pre_tokens.shape[-1])
        # `cat_in = [mod_pooled_all_5, phys_emb]`: extract pure physics embedding only!
        phys_emb = cat_in[:, d_model:]
        pure_cat = torch.cat([pre_tokens[:, PRICE_IDX], phys_emb], dim=-1)
        core_anchor = self.base_fusion_norm(self.base_fusion_proj(pure_cat))

        # Reconstruct exact post-3L tokens with live autograd through `holographic_3l`!
        if self._post3l_readback is not None and self._post3l_readback.shape == pre_tokens.shape:
            mask_b = (mod_mask > 0.5).unsqueeze(-1)
            post_tokens = torch.where(
                mask_b,
                pre_tokens + self._post3l_readback.to(dtype=pre_tokens.dtype),
                torch.zeros_like(pre_tokens),
            )
        else:
            post_tokens = pre_tokens

        fused, diag = frontier(
            post_tokens,
            mod_mask,
            core_anchor,
            modality_age=mod_age,
            align_mod_tokens=pre_tokens,
        )
        self._last_diag = diag
        return fused


def _freeze_bypassed_objects(objs: Sequence[Any]) -> Callable[[], None]:
    """Set `requires_grad=False` on bypassed legacy modules/params and restore on detach."""
    saved: list[tuple[nn.Parameter, bool]] = []
    seen_ids: set[int] = set()
    for obj in objs:
        if obj is None:
            continue
        if isinstance(obj, nn.Parameter):
            params: Sequence[nn.Parameter] = (obj,)
        elif isinstance(obj, nn.Module):
            params = list(obj.parameters())
        else:
            continue
        for p in params:
            pid = id(p)
            if pid not in seen_ids:
                seen_ids.add(pid)
                saved.append((p, bool(p.requires_grad)))
                p.requires_grad_(False)

    def _restore() -> None:
        for p, orig_rg in saved:
            p.requires_grad_(orig_rg)

    return _restore


def _unbind_self_method(owner: nn.Module, bound_or_fn: Any) -> tuple[Any, bool]:
    """Unbind a method bound to `owner` so `copy.deepcopy(owner)` dispatches on the copy."""
    if getattr(bound_or_fn, "__self__", None) is owner:
        return bound_or_fn.__func__, True
    return bound_or_fn, False


def _f2_capture_readback_hook(mod: nn.Module, _inp: Any, out: torch.Tensor) -> None:
    """Module-level F2 readback hook resolving the per-instance shim box (deepcopy-safe)."""
    box = getattr(mod, "_mm_f2_shim_box", None)
    if isinstance(box, list) and box:
        box[0]._post3l_readback = out


def _attach_mmarrs_family(
    model: nn.Module,
    resolved_fam: str,
    cfg: MultimodalFrontierConfig,
    *,
    upgrade_slot_encoders: bool,
) -> tuple[MultimodalFrontierModule, dict[str, ObservedSlotEncoder], Callable[[], None]]:
    """Attach Multimodal Frontier cleanly to F1 (`t15b`), F3 (`v14c`), or F4 (`cog_v2`)."""
    c = model.config  # type: ignore[attr-defined]
    d = int(c.hidden_dim)
    ref_param = next(model.parameters())
    dev, dt = ref_param.device, ref_param.dtype

    frontier = MultimodalFrontierModule(cfg).to(device=dev, dtype=dt)
    slot_encoders: dict[str, ObservedSlotEncoder] = {}
    bypassed: list[Any] = []
    fund_packed = int(c.fundamentals_dim) == 78
    macro_packed = int(c.macro_dim) == 420
    if upgrade_slot_encoders:
        slot_fund = ObservedSlotEncoder(
            n_slots=26 if fund_packed else int(c.fundamentals_dim),
            hidden_dim=d,
            max_staleness_days=cfg.max_staleness_days,
            staleness_halflife_days=63.0,
            eps=cfg.eps,
        ).to(device=dev, dtype=dt)
        slot_macro = ObservedSlotEncoder(
            n_slots=140 if macro_packed else int(c.macro_dim),
            hidden_dim=d,
            max_staleness_days=cfg.max_staleness_days,
            staleness_halflife_days=30.0,
            eps=cfg.eps,
        ).to(device=dev, dtype=dt)
        model.mm_frontier_slot_fund = slot_fund  # type: ignore[assignment]
        model.mm_frontier_slot_macro = slot_macro  # type: ignore[assignment]
        slot_encoders["fundamentals"] = slot_fund
        slot_encoders["macro"] = slot_macro
        bypassed.extend(
            [getattr(model, "enc_fundamentals", None), getattr(model, "enc_macro", None)]
        )

    orig_encode = model._encode_modalities
    orig_forward_session = model.forward_session
    orig_fs_fn, orig_fs_bound = _unbind_self_method(model, orig_forward_session)
    orig_conflict_fusion = getattr(model, "conflict_fusion", None)
    orig_ssl_alignment = getattr(model, "ssl_alignment", None)
    cog_core = getattr(model, "cognitive_core", None)
    uses_f4_ce = bool(
        cog_core is not None and getattr(cog_core, "context_engineer", None) is not None
    )
    orig_ce = getattr(cog_core, "context_engineer", None) if uses_f4_ce else None

    # Bypass legacy `ssl_alignment` while attached so MM0..MM3 have zero SSL confounding!
    if orig_ssl_alignment is not None:
        model.ssl_alignment = None  # type: ignore[assignment]
        bypassed.append(orig_ssl_alignment)

    if uses_f4_ce and cog_core is not None and orig_ce is not None:
        shim: nn.Module = _ContextEngineerFrontierShim(frontier, orig_ce)
        cog_core.context_engineer = shim  # type: ignore[assignment]
        # Freeze legacy ContextEngineer SNR scorer params bypassed by frontier
        for attr in (
            "tok_norm",
            "tok_scorer",
            "phys_norm",
            "ctx_scorer",
            "modality_prior",
            "age_decay_raw",
        ):
            bypassed.append(getattr(orig_ce, attr, None))
    else:
        shim = _MMARRSConflictFusionShim(frontier, model.fusion_proj, model.fusion_norm)  # type: ignore[arg-type]
        model.conflict_fusion = shim  # type: ignore[assignment]
        bypassed.append(getattr(model, "set_modality_fusion", None))
    restore_bypassed = _freeze_bypassed_objects(bypassed)

    def _wrapped_encode_modalities(
        self_m: nn.Module,
        batch: dict[str, torch.Tensor],
        *,
        fm8_partition_ids: torch.Tensor | None = None,
        single_part_legacy_parity: bool = True,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        _ = kwargs
        prices_raw = batch["prices"]
        n_assets = int(prices_raw.shape[0])
        device, dtype = prices_raw.device, prices_raw.dtype
        mc = self_m.config  # type: ignore[attr-defined]

        raw_mask = batch.get("modality_mask")
        if raw_mask is None:
            mask = torch.ones((n_assets, 5), device=device, dtype=dtype)
        else:
            rm = raw_mask.to(device=device, dtype=dtype)
            mask = torch.where(torch.isfinite(rm), rm.clamp(0.0, 1.0), torch.zeros_like(rm))
        mask_bool = mask > 0.5
        if fm8_partition_ids is not None and n_assets > 0:
            from .granular_heads import _prepare_fm8_buckets

            _, _vp_mm, _ = _prepare_fm8_buckets(fm8_partition_ids, n_assets, device)
            mask_bool = mask_bool & _vp_mm.unsqueeze(-1)
            mask = torch.where(_vp_mm.unsqueeze(-1), mask, torch.zeros_like(mask))

        raw_age = batch.get("modality_age")
        age_t: torch.Tensor | None = None
        if isinstance(raw_age, torch.Tensor) and raw_age.shape[0] == n_assets:
            ag = raw_age.to(device=device, dtype=dtype)
            age_t = torch.where(
                mask_bool & torch.isfinite(ag),
                ag.clamp(0.0, cfg.max_staleness_days),
                torch.zeros_like(ag),
            )

        def _get_isolated(key: str, dim: int, col: int) -> torch.Tensor:
            val = batch.get(key)
            if val is None:
                return torch.zeros((n_assets, dim), device=device, dtype=dtype)
            t = val.to(device=device, dtype=dtype)
            ok = mask_bool[:, col : col + 1] & torch.isfinite(t)
            return torch.where(ok, t, torch.zeros_like(t))

        # Prices (strictly masked & finite-isolated)
        p_t = prices_raw.to(device=device, dtype=dtype)
        p_safe = torch.where(mask_bool[:, 0:1] & torch.isfinite(p_t), p_t, torch.zeros_like(p_t))
        pp_kw: dict[str, Any] = (
            {
                "fm8_partition_ids": fm8_partition_ids,
                "single_part_legacy_parity": bool(single_part_legacy_parity),
            }
            if fm8_partition_ids is not None
            else {}
        )
        prices_in = self_m._preprocess_cross_section(  # type: ignore[operator]
            p_safe,
            apply_gaussian_rank=True,
            preserve_nonfinite=False,
            present_row_mask=mask_bool[:, 0],
            **pp_kw,
        )
        m0 = self_m.enc_prices(prices_in)  # type: ignore[operator]

        # Fundamentals & Macro via ObservedSlotEncoder (bit-exact slot & modality isolation!)
        if upgrade_slot_encoders and hasattr(self_m, "mm_frontier_slot_fund"):
            m1 = _encode_slot_modality_strict(
                self_m.mm_frontier_slot_fund,  # type: ignore[arg-type]
                batch.get("fundamentals"),
                mask_bool[:, FUND_IDX : FUND_IDX + 1],
                n_assets=n_assets,
                raw_dim=int(mc.fundamentals_dim),
                obs_mask=batch.get("fundamentals_obs_mask"),
                age_col=age_t[:, FUND_IDX : FUND_IDX + 1] if age_t is not None else None,
                is_packed_v31=fund_packed,
                max_staleness_days=cfg.max_staleness_days,
                device=device,
                dtype=dtype,
            )
            m2 = _encode_slot_modality_strict(
                self_m.mm_frontier_slot_macro,  # type: ignore[arg-type]
                batch.get("macro"),
                mask_bool[:, MACRO_IDX : MACRO_IDX + 1],
                n_assets=n_assets,
                raw_dim=int(mc.macro_dim),
                obs_mask=batch.get("macro_obs_mask"),
                age_col=age_t[:, MACRO_IDX : MACRO_IDX + 1] if age_t is not None else None,
                is_packed_v31=macro_packed,
                max_staleness_days=cfg.max_staleness_days,
                device=device,
                dtype=dtype,
            )
        else:
            f_clean = _get_isolated("fundamentals", int(mc.fundamentals_dim), FUND_IDX)
            f_in = self_m._preprocess_cross_section(  # type: ignore[operator]
                f_clean,
                apply_gaussian_rank=True,
                present_row_mask=mask_bool[:, FUND_IDX],
                **pp_kw,
            )
            m1 = self_m.enc_fundamentals(f_in)  # type: ignore[operator]
            m2 = self_m.enc_macro(_get_isolated("macro", int(mc.macro_dim), MACRO_IDX))  # type: ignore[operator]

        m3 = self_m.enc_news(_get_isolated("news", int(mc.news_dim), NEWS_IDX))  # type: ignore[operator]
        m4 = self_m.enc_charts(_get_isolated("charts", int(mc.charts_dim), CHART_IDX))  # type: ignore[operator]
        tokens = torch.stack([m0, m1, m2, m3, m4], dim=1)
        tokens = torch.where(mask_bool.unsqueeze(-1), tokens, torch.zeros_like(tokens))
        # Stash pre-3L disjoint tokens BEFORE `holographic_3l` mixes modalities!
        shim_m = (
            self_m.cognitive_core.context_engineer  # type: ignore[union-attr]
            if uses_f4_ce
            else self_m.conflict_fusion
        )
        shim_m._pre3l_tokens = tokens  # type: ignore[union-attr]
        return tokens, mask, prices_in

    def _wrapped_forward_session(
        self_m: nn.Module,
        batch: dict[str, torch.Tensor],
        state: dict[str, object] | None = None,
        *,
        enable_early_exit: bool | None = None,
        **kwargs: object,
    ) -> dict[str, object]:
        prices = batch["prices"]
        n_assets = int(prices.shape[0])
        if n_assets == 0:
            return _build_empty_session_output(
                self_m, device=prices.device, dtype=prices.dtype, state=state
            )
        clean_batch = _sanitize_batch_modalities(batch, max_staleness_days=cfg.max_staleness_days)
        shim_m = (
            self_m.cognitive_core.context_engineer  # type: ignore[union-attr]
            if uses_f4_ce
            else self_m.conflict_fusion
        )
        shim_m._pre3l_tokens = None  # type: ignore[union-attr]
        shim_m._last_diag = None  # type: ignore[union-attr]
        try:
            if orig_fs_bound:
                out = orig_fs_fn(
                    self_m, clean_batch, state=state, enable_early_exit=enable_early_exit, **kwargs
                )
            else:
                out = orig_fs_fn(
                    clean_batch, state=state, enable_early_exit=enable_early_exit, **kwargs
                )
            last_d = shim_m._last_diag  # type: ignore[union-attr]
        finally:
            shim_m._pre3l_tokens = None  # type: ignore[union-attr]
            shim_m._last_diag = None  # type: ignore[union-attr]
        return _attach_diag_to_output(
            out, last_d, device=prices.device, dtype=prices.dtype, n_assets=n_assets
        )

    model._encode_modalities = types.MethodType(_wrapped_encode_modalities, model)  # type: ignore[method-assign]
    model.forward_session = types.MethodType(_wrapped_forward_session, model)  # type: ignore[method-assign]
    model.mm_frontier_adapter = frontier  # type: ignore[assignment]

    def _detach() -> None:
        restore_bypassed()
        model._encode_modalities = orig_encode  # type: ignore[method-assign]
        model.forward_session = orig_forward_session  # type: ignore[method-assign]
        if orig_ssl_alignment is not None:
            model.ssl_alignment = orig_ssl_alignment  # type: ignore[assignment]
        if uses_f4_ce and cog_core is not None:
            cog_core.context_engineer = orig_ce  # type: ignore[assignment]
        else:
            model.conflict_fusion = orig_conflict_fusion  # type: ignore[assignment]
        for attr in ("mm_frontier_adapter", "mm_frontier_slot_fund", "mm_frontier_slot_macro"):
            if hasattr(model, attr):
                delattr(model, attr)

    return frontier, slot_encoders, _detach


def _attach_f2_neuro_brain(
    model: nn.Module,
    cfg: MultimodalFrontierConfig,
    *,
    upgrade_slot_encoders: bool,
) -> tuple[MultimodalFrontierModule, dict[str, ObservedSlotEncoder], Callable[[], None]]:
    """Attach Multimodal Frontier cleanly to F2 (`StandaloneHolographicBrainModel`)."""
    c = model.config  # type: ignore[attr-defined]
    d = int(c.hidden_dim)
    ref_param = next(model.parameters())
    dev, dt = ref_param.device, ref_param.dtype

    frontier = MultimodalFrontierModule(cfg).to(device=dev, dtype=dt)
    slot_encoders: dict[str, ObservedSlotEncoder] = {}
    bypassed_f2: list[Any] = []
    fund_packed = int(c.fundamentals_dim) == 78
    macro_packed = int(c.macro_dim) == 420
    if upgrade_slot_encoders:
        slot_fund = ObservedSlotEncoder(
            n_slots=26 if fund_packed else int(c.fundamentals_dim),
            hidden_dim=d,
            max_staleness_days=cfg.max_staleness_days,
            staleness_halflife_days=63.0,
            eps=cfg.eps,
        ).to(device=dev, dtype=dt)
        slot_macro = ObservedSlotEncoder(
            n_slots=140 if macro_packed else int(c.macro_dim),
            hidden_dim=d,
            max_staleness_days=cfg.max_staleness_days,
            staleness_halflife_days=30.0,
            eps=cfg.eps,
        ).to(device=dev, dtype=dt)
        model.mm_frontier_slot_fund = slot_fund  # type: ignore[assignment]
        model.mm_frontier_slot_macro = slot_macro  # type: ignore[assignment]
        slot_encoders["fundamentals"] = slot_fund
        slot_encoders["macro"] = slot_macro
        bypassed_f2.extend(
            [getattr(model, "enc_fundamentals", None), getattr(model, "enc_macro", None)]
        )
    restore_bypassed_f2 = _freeze_bypassed_objects(bypassed_f2)

    orig_encode = model._encode_modalities
    orig_forward_session = model.forward_session
    orig_fs_fn, orig_fs_bound = _unbind_self_method(model, orig_forward_session)
    orig_fusion_proj = model.fusion_proj
    orig_fusion_norm = model.fusion_norm
    shim = _F2FusionProjShim(frontier, orig_fusion_proj, orig_fusion_norm)  # type: ignore[arg-type]
    model.fusion_proj = shim  # type: ignore[assignment]
    # Replace outer `fusion_norm` with Identity so fused output is NOT double-normalized!
    model.fusion_norm = nn.Identity()  # type: ignore[assignment]

    # Forward hook on `holographic_3l.readback` captures post-3L delta with live autograd!
    holo_3l = getattr(model, "holographic_3l", None)
    readback_mod = getattr(holo_3l, "readback", None) if holo_3l is not None else None
    hook_handle: Any = None
    if isinstance(readback_mod, nn.Module):
        readback_mod._mm_f2_shim_box = [shim]  # type: ignore[attr-defined]
        hook_handle = readback_mod.register_forward_hook(_f2_capture_readback_hook)

    def _wrapped_encode_modalities(
        self_m: nn.Module,
        batch: dict[str, torch.Tensor],
        *,
        fm8_partition_ids: torch.Tensor | None = None,
        single_part_legacy_parity: bool = True,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        _ = (single_part_legacy_parity, kwargs)
        from .neuro_brain_sota import _lgn_dual_transform

        prices = batch["prices"]
        n_assets = int(prices.shape[0])
        device, dtype = prices.device, prices.dtype
        mc = self_m.config  # type: ignore[attr-defined]

        raw_mask = batch.get("modality_mask")
        if raw_mask is None:
            mask_bool = torch.ones((n_assets, 5), device=device, dtype=torch.bool)
        else:
            rm = raw_mask.to(device=device)
            mask_bool = torch.isfinite(rm) & (rm > 0.5)
        if fm8_partition_ids is not None and n_assets > 0:
            from .granular_heads import _prepare_fm8_buckets

            _, _vp_f2, _ = _prepare_fm8_buckets(fm8_partition_ids, n_assets, device)
            mask_bool = mask_bool & _vp_f2.unsqueeze(-1)
        mask_t = mask_bool.to(dtype=dtype)

        raw_age = batch.get("modality_age")
        age_t: torch.Tensor | None = None
        if isinstance(raw_age, torch.Tensor) and raw_age.shape[0] == n_assets:
            ag = raw_age.to(device=device, dtype=dtype)
            age_t = torch.where(
                mask_bool & torch.isfinite(ag),
                ag.clamp(0.0, cfg.max_staleness_days),
                torch.zeros_like(ag),
            )

        def _get_iso(key: str, dim: int, col: int) -> torch.Tensor:
            val = batch.get(key)
            if val is None:
                return torch.zeros((n_assets, dim), device=device, dtype=dtype)
            t = val.to(device=device, dtype=dtype)
            ok = mask_bool[:, col : col + 1] & torch.isfinite(t)
            return torch.where(ok, t, torch.zeros_like(t))

        p_raw = _get_iso("prices", int(mc.prices_dim), PRICE_IDX)
        p_in = (
            _lgn_dual_transform(
                p_raw, present_row_mask=mask_bool[:, 0], fm8_partition_ids=fm8_partition_ids
            )
            if mc.use_lgn_dual_input
            else p_raw
        )
        m0 = self_m.enc_prices(p_in)  # type: ignore[operator]

        if upgrade_slot_encoders and hasattr(self_m, "mm_frontier_slot_fund"):
            m1 = _encode_slot_modality_strict(
                self_m.mm_frontier_slot_fund,  # type: ignore[arg-type]
                batch.get("fundamentals"),
                mask_bool[:, FUND_IDX : FUND_IDX + 1],
                n_assets=n_assets,
                raw_dim=int(mc.fundamentals_dim),
                obs_mask=batch.get("fundamentals_obs_mask"),
                age_col=age_t[:, FUND_IDX : FUND_IDX + 1] if age_t is not None else None,
                is_packed_v31=fund_packed,
                max_staleness_days=cfg.max_staleness_days,
                device=device,
                dtype=dtype,
            )
            m2 = _encode_slot_modality_strict(
                self_m.mm_frontier_slot_macro,  # type: ignore[arg-type]
                batch.get("macro"),
                mask_bool[:, MACRO_IDX : MACRO_IDX + 1],
                n_assets=n_assets,
                raw_dim=int(mc.macro_dim),
                obs_mask=batch.get("macro_obs_mask"),
                age_col=age_t[:, MACRO_IDX : MACRO_IDX + 1] if age_t is not None else None,
                is_packed_v31=macro_packed,
                max_staleness_days=cfg.max_staleness_days,
                device=device,
                dtype=dtype,
            )
        else:
            f_raw = _get_iso("fundamentals", int(mc.fundamentals_dim), FUND_IDX)
            f_in = (
                _lgn_dual_transform(
                    f_raw, present_row_mask=mask_bool[:, 1], fm8_partition_ids=fm8_partition_ids
                )
                if mc.use_lgn_dual_input
                else f_raw
            )
            m1 = self_m.enc_fundamentals(f_in)  # type: ignore[operator]
            m2 = self_m.enc_macro(_get_iso("macro", int(mc.macro_dim), MACRO_IDX))  # type: ignore[operator]

        m3 = self_m.enc_news(_get_iso("news", int(mc.news_dim), NEWS_IDX))  # type: ignore[operator]
        m4 = self_m.enc_charts(_get_iso("charts", int(mc.charts_dim), CHART_IDX))  # type: ignore[operator]

        tokens = torch.stack([m0, m1, m2, m3, m4], dim=1)
        tokens = torch.where(mask_bool.unsqueeze(-1), tokens, torch.zeros_like(tokens))
        self_m.fusion_proj._stash = (tokens, mask_t, age_t)  # type: ignore[union-attr]
        return tokens, mask_t

    def _wrapped_forward_session(
        self_m: nn.Module,
        batch: dict[str, torch.Tensor],
        state: dict[str, object] | None = None,
        **kwargs: object,
    ) -> dict[str, object]:
        prices = batch["prices"]
        n_assets = int(prices.shape[0])
        if n_assets == 0:
            return _build_empty_session_output(
                self_m, device=prices.device, dtype=prices.dtype, state=state
            )
        clean_batch = _sanitize_batch_modalities(batch, max_staleness_days=cfg.max_staleness_days)
        shim_m = self_m.fusion_proj
        shim_m._stash = None  # type: ignore[union-attr]
        shim_m._post3l_readback = None  # type: ignore[union-attr]
        shim_m._last_diag = None  # type: ignore[union-attr]
        try:
            if orig_fs_bound:
                out = orig_fs_fn(self_m, clean_batch, state=state, **kwargs)
            else:
                out = orig_fs_fn(clean_batch, state=state, **kwargs)
            last_d = shim_m._last_diag  # type: ignore[union-attr]
        finally:
            shim_m._stash = None  # type: ignore[union-attr]
            shim_m._post3l_readback = None  # type: ignore[union-attr]
            shim_m._last_diag = None  # type: ignore[union-attr]
        return _attach_diag_to_output(
            out, last_d, device=prices.device, dtype=prices.dtype, n_assets=n_assets
        )

    model._encode_modalities = types.MethodType(_wrapped_encode_modalities, model)  # type: ignore[method-assign]
    model.forward_session = types.MethodType(_wrapped_forward_session, model)  # type: ignore[method-assign]
    model.mm_frontier_adapter = frontier  # type: ignore[assignment]

    def _detach() -> None:
        if hook_handle is not None:
            hook_handle.remove()
        if isinstance(readback_mod, nn.Module) and hasattr(readback_mod, "_mm_f2_shim_box"):
            delattr(readback_mod, "_mm_f2_shim_box")
        restore_bypassed_f2()
        model._encode_modalities = orig_encode  # type: ignore[method-assign]
        model.forward_session = orig_forward_session  # type: ignore[method-assign]
        model.fusion_proj = orig_fusion_proj  # type: ignore[assignment]
        model.fusion_norm = orig_fusion_norm  # type: ignore[assignment]
        for attr in ("mm_frontier_adapter", "mm_frontier_slot_fund", "mm_frontier_slot_macro"):
            if hasattr(model, attr):
                delattr(model, attr)

    return frontier, slot_encoders, _detach


def _attach_3mem_v3_v4(
    model: nn.Module,
    cfg: MultimodalFrontierConfig,
    *,
    upgrade_slot_encoders: bool,
) -> tuple[MultimodalFrontierModule, dict[str, ObservedSlotEncoder], Callable[[], None]]:
    """Attach Multimodal Frontier cleanly to Crown-Jewel 3-Memory MARS-TITAN v3/v4 (`M5`/`M7`)."""
    c = model.config  # type: ignore[attr-defined]
    d = int(c.hidden_dim)
    ref_param = next(model.parameters())
    dev, dt = ref_param.device, ref_param.dtype

    frontier = MultimodalFrontierModule(cfg).to(device=dev, dtype=dt)
    slot_encoders: dict[str, ObservedSlotEncoder] = {}
    bypassed_3m: list[Any] = [
        getattr(model, "set_modality_fusion", None),
        getattr(model, "set_fusion", None),
    ]
    fund_packed = int(c.fundamentals_dim) == 78
    macro_packed = int(c.macro_dim) == 420

    # Reuse existing ObservedSlotEncoders when M1/M5/M7 already created them; else attach cleanly
    if upgrade_slot_encoders:
        if isinstance(getattr(model, "enc_fundamentals", None), ObservedSlotEncoder):
            slot_fund = model.enc_fundamentals  # type: ignore[assignment]
            added_slot_fund = False
        else:
            slot_fund = ObservedSlotEncoder(
                n_slots=26 if fund_packed else int(c.fundamentals_dim),
                hidden_dim=d,
                max_staleness_days=cfg.max_staleness_days,
                staleness_halflife_days=63.0,
                eps=cfg.eps,
            ).to(device=dev, dtype=dt)
            model.mm_frontier_slot_fund = slot_fund  # type: ignore[assignment]
            added_slot_fund = True
            bypassed_3m.append(getattr(model, "enc_fundamentals", None))
        if isinstance(getattr(model, "enc_macro", None), ObservedSlotEncoder):
            slot_macro = model.enc_macro  # type: ignore[assignment]
            added_slot_macro = False
        else:
            slot_macro = ObservedSlotEncoder(
                n_slots=140 if macro_packed else int(c.macro_dim),
                hidden_dim=d,
                max_staleness_days=cfg.max_staleness_days,
                staleness_halflife_days=30.0,
                eps=cfg.eps,
            ).to(device=dev, dtype=dt)
            model.mm_frontier_slot_macro = slot_macro  # type: ignore[assignment]
            added_slot_macro = True
            bypassed_3m.append(getattr(model, "enc_macro", None))
        slot_encoders["fundamentals"] = slot_fund
        slot_encoders["macro"] = slot_macro
    else:
        added_slot_fund = False
        added_slot_macro = False
    restore_bypassed_3m = _freeze_bypassed_objects(bypassed_3m)

    orig_encode = model._encode_modalities
    orig_encode_pre = model._encode_pre_memory
    orig_forward_session = model.forward_session
    orig_fs_fn, orig_fs_bound = _unbind_self_method(model, orig_forward_session)
    model._mm_3mem_state_box = dict(in_forward=False, last_diag=None)  # type: ignore[attr-defined]

    def _wrapped_encode_modalities(
        self_m: nn.Module,
        batch: dict[str, torch.Tensor],
        *,
        fm8_partition_ids: torch.Tensor | None = None,
        single_part_legacy_parity: bool = True,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        _ = kwargs
        prices_raw = batch["prices"]
        n_assets = int(prices_raw.shape[0])
        device, dtype = prices_raw.device, prices_raw.dtype
        mc = self_m.config  # type: ignore[attr-defined]

        raw_mask = batch.get("modality_mask")
        if raw_mask is None:
            mask = torch.ones((n_assets, 5), device=device, dtype=dtype)
        else:
            rm = raw_mask.to(device=device, dtype=dtype)
            mask = torch.where(torch.isfinite(rm), rm.clamp(0.0, 1.0), torch.zeros_like(rm))
        mask_bool = mask > 0.5
        if fm8_partition_ids is not None and n_assets > 0:
            from .granular_heads import _prepare_fm8_buckets

            _, _vp_mm3, _ = _prepare_fm8_buckets(fm8_partition_ids, n_assets, device)
            mask_bool = mask_bool & _vp_mm3.unsqueeze(-1)
            mask = torch.where(_vp_mm3.unsqueeze(-1), mask, torch.zeros_like(mask))

        raw_age = batch.get("modality_age")
        age_clean: torch.Tensor | None = None
        if isinstance(raw_age, torch.Tensor) and raw_age.shape[0] == n_assets:
            ag = raw_age.to(device=device, dtype=dtype)
            age_clean = torch.where(
                mask_bool & torch.isfinite(ag),
                ag.clamp(0.0, cfg.max_staleness_days),
                torch.zeros_like(ag),
            )

        def _get_clean(key: str, dim: int, col: int) -> torch.Tensor:
            val = batch.get(key)
            if val is None:
                return torch.zeros((n_assets, dim), device=device, dtype=dtype)
            t = val.to(device=device, dtype=dtype)
            ok = torch.isfinite(t) & mask_bool[:, col : col + 1]
            return torch.where(ok, t, torch.zeros_like(t))

        prices_clean = _get_clean("prices", int(mc.prices_dim), PRICE_IDX)
        pp_kw: dict[str, Any] = (
            {
                "fm8_partition_ids": fm8_partition_ids,
                "single_part_legacy_parity": bool(single_part_legacy_parity),
            }
            if fm8_partition_ids is not None
            else {}
        )
        prices_in = self_m._preprocess_cross_section(  # type: ignore[operator]
            prices_clean, apply_gaussian_rank=True, present_row_mask=mask_bool[:, 0], **pp_kw
        )
        m0 = self_m.enc_prices(prices_in)  # type: ignore[operator]

        if upgrade_slot_encoders:
            sf_mod = (
                self_m.mm_frontier_slot_fund
                if hasattr(self_m, "mm_frontier_slot_fund")
                else self_m.enc_fundamentals
            )
            sm_mod = (
                self_m.mm_frontier_slot_macro
                if hasattr(self_m, "mm_frontier_slot_macro")
                else self_m.enc_macro
            )
            m1 = _encode_slot_modality_strict(
                sf_mod,  # type: ignore[arg-type]
                batch.get("fundamentals"),
                mask_bool[:, FUND_IDX : FUND_IDX + 1],
                n_assets=n_assets,
                raw_dim=int(mc.fundamentals_dim),
                obs_mask=batch.get("fundamentals_obs_mask"),
                age_col=age_clean[:, FUND_IDX : FUND_IDX + 1] if age_clean is not None else None,
                is_packed_v31=fund_packed,
                max_staleness_days=cfg.max_staleness_days,
                device=device,
                dtype=dtype,
            )
            m2 = _encode_slot_modality_strict(
                sm_mod,  # type: ignore[arg-type]
                batch.get("macro"),
                mask_bool[:, MACRO_IDX : MACRO_IDX + 1],
                n_assets=n_assets,
                raw_dim=int(mc.macro_dim),
                obs_mask=batch.get("macro_obs_mask"),
                age_col=age_clean[:, MACRO_IDX : MACRO_IDX + 1] if age_clean is not None else None,
                is_packed_v31=macro_packed,
                max_staleness_days=cfg.max_staleness_days,
                device=device,
                dtype=dtype,
            )
        else:
            f_clean = _get_clean("fundamentals", int(mc.fundamentals_dim), FUND_IDX)
            f_in = self_m._preprocess_cross_section(  # type: ignore[operator]
                f_clean,
                apply_gaussian_rank=True,
                present_row_mask=mask_bool[:, FUND_IDX],
                **pp_kw,
            )
            m1 = self_m.enc_fundamentals(f_in)  # type: ignore[operator]
            m_smooth = _smooth_compress_features(
                _get_clean("macro", int(mc.macro_dim), MACRO_IDX),
                mask_bool[:, MACRO_IDX : MACRO_IDX + 1],
            )
            m2 = self_m.enc_macro(m_smooth)  # type: ignore[operator]

        m3 = self_m.enc_news(  # type: ignore[operator]
            _smooth_compress_features(
                _get_clean("news", int(mc.news_dim), NEWS_IDX),
                mask_bool[:, NEWS_IDX : NEWS_IDX + 1],
            )
        )
        m4 = self_m.enc_charts(  # type: ignore[operator]
            _smooth_compress_features(
                _get_clean("charts", int(mc.charts_dim), CHART_IDX),
                mask_bool[:, CHART_IDX : CHART_IDX + 1],
            )
        )
        tokens = torch.stack([m0, m1, m2, m3, m4], dim=1)
        tokens = torch.where(mask_bool.unsqueeze(-1), tokens, torch.zeros_like(tokens))
        return tokens, mask, prices_in, age_clean

    def _wrapped_encode_pre_memory(
        self_m: nn.Module,
        batch: dict[str, torch.Tensor],
        *,
        fm8_partition_ids: torch.Tensor | None = None,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        dict[str, torch.Tensor],
    ]:
        prices_raw = batch["prices"]
        n_assets = int(prices_raw.shape[0])
        device, dtype = prices_raw.device, prices_raw.dtype
        mc = self_m.config  # type: ignore[attr-defined]
        explicit_batch_fm8 = isinstance(batch.get("fm8_partition_ids"), torch.Tensor) or isinstance(
            batch.get("fm8_partition_id"), torch.Tensor
        )
        single_part_legacy_parity = not explicit_batch_fm8
        _vp_pre: torch.Tensor | None = None
        _ps_pre: torch.Tensor | None = None
        if fm8_partition_ids is not None and n_assets > 0:
            from .granular_heads import _FM8_NUM_BUCKETS, _prepare_fm8_buckets

            _, _vp_pre, _ps_pre = _prepare_fm8_buckets(fm8_partition_ids, n_assets, device)

        if fm8_partition_ids is not None:
            mod_tokens, mod_mask, prices_in, mod_age = self_m._encode_modalities(  # type: ignore[operator]
                batch,
                fm8_partition_ids=fm8_partition_ids,
                single_part_legacy_parity=single_part_legacy_parity,
            )
        else:
            mod_tokens, mod_mask, prices_in, mod_age = self_m._encode_modalities(batch)  # type: ignore[operator]

        phys_raw = batch.get("physics_v4") if "physics_v4" in batch else batch.get("physics")
        if phys_raw is None:
            phys_z = torch.zeros((n_assets, int(mc.physics_dim)), device=device, dtype=dtype)
            phys_in = (
                torch.cat([phys_z, phys_z], dim=-1) if mc.use_dual_level_rank_input else phys_z
            )
        else:
            phys_t = phys_raw.to(device=device, dtype=dtype)
            if _vp_pre is not None:
                phys_t = torch.where(_vp_pre.unsqueeze(-1), phys_t, torch.zeros_like(phys_t))
            phys_kw: dict[str, Any] = (
                {
                    "fm8_partition_ids": fm8_partition_ids,
                    "single_part_legacy_parity": single_part_legacy_parity,
                }
                if fm8_partition_ids is not None
                else {}
            )
            phys_in = self_m._preprocess_cross_section(  # type: ignore[operator]
                phys_t,
                apply_gaussian_rank=True,
                present_row_mask=_vp_pre,
                **phys_kw,
            )
        phys_emb = self_m.enc_physics(phys_in)  # type: ignore[operator]
        if _vp_pre is not None:
            phys_emb = torch.where(_vp_pre.unsqueeze(-1), phys_emb, torch.zeros_like(phys_emb))

        ctx_raw = (
            batch.get("high_snr_context") if "high_snr_context" in batch else batch.get("context")
        )
        if ctx_raw is None:
            ctx = torch.zeros((n_assets, int(mc.context_dim)), device=device, dtype=dtype)
        else:
            ctx = _smooth_compress_features(ctx_raw.to(device=device, dtype=dtype))
        if _vp_pre is not None:
            ctx = torch.where(_vp_pre.unsqueeze(-1), ctx, torch.zeros_like(ctx))

        regime_raw = batch.get("regime_vec")
        if isinstance(regime_raw, torch.Tensor):
            rv_t = regime_raw.to(device=device, dtype=dtype)
            if rv_t.ndim == 2 and int(rv_t.shape[0]) == n_assets:
                regime_vec = _smooth_compress_features(rv_t)
                if _vp_pre is not None:
                    regime_vec = torch.where(
                        _vp_pre.unsqueeze(-1), regime_vec, torch.zeros_like(regime_vec)
                    )
            else:
                regime_vec = _smooth_compress_features(rv_t.reshape(-1))
        elif _vp_pre is not None and _ps_pre is not None:
            if single_part_legacy_parity:
                _cnt_reg = _vp_pre.to(dtype=torch.float64).sum().clamp_min(1.0)
                _reg_masked = (ctx.to(dtype=torch.float64).sum(dim=0) / _cnt_reg).to(dtype=dtype)
                regime_vec = torch.where(_vp_pre.all(), ctx.mean(dim=0), _reg_masked)
            else:
                c_dim = int(ctx.shape[-1])
                cnt_b = torch.zeros((_FM8_NUM_BUCKETS, 1), device=device, dtype=torch.float64)
                cnt_b.scatter_add_(
                    0, _ps_pre.unsqueeze(-1), _vp_pre.unsqueeze(-1).to(torch.float64)
                )
                ctx64 = torch.where(
                    _vp_pre.unsqueeze(-1),
                    ctx.to(dtype=torch.float64),
                    torch.zeros((n_assets, c_dim), device=device, dtype=torch.float64),
                )
                rsum_b = torch.zeros((_FM8_NUM_BUCKETS, c_dim), device=device, dtype=torch.float64)
                rsum_b.scatter_add_(0, _ps_pre.unsqueeze(-1).expand(n_assets, c_dim), ctx64)
                reg_2d = (rsum_b / cnt_b.clamp_min(1.0))[_ps_pre].to(dtype=dtype)
                regime_vec = torch.where(_vp_pre.unsqueeze(-1), reg_2d, torch.zeros_like(reg_2d))
        else:
            regime_vec = ctx.mean(dim=0)

        core_anchor = self_m.fusion_norm(  # type: ignore[operator]
            self_m.fusion_proj(torch.cat([mod_tokens[:, PRICE_IDX], phys_emb], dim=-1))  # type: ignore[operator]
        )
        sbox = self_m._mm_3mem_state_box  # type: ignore[attr-defined]
        run_al = bool(self_m.training and sbox["in_forward"] and not explicit_batch_fm8)
        h_raw, f_diag = self_m.mm_frontier_adapter(  # type: ignore[operator]
            mod_tokens,
            mod_mask,
            core_anchor,
            modality_age=mod_age,
            run_aligner=run_al,
        )
        if sbox["in_forward"]:
            sbox["last_diag"] = f_diag

        if self_m.enc_tabm_skip is not None:
            h_raw = h_raw + self_m.enc_tabm_skip(torch.cat([prices_in, phys_in], dim=-1))  # type: ignore[operator]
        if _vp_pre is not None:
            h_raw = torch.where(_vp_pre.unsqueeze(-1), h_raw, torch.zeros_like(h_raw))
        if n_assets >= 2:
            if fm8_partition_ids is not None and _vp_pre is not None and _ps_pre is not None:
                from mars_titan.v15.tier_b.intra_family_deep_coupling import (
                    fm8_partitioned_zscore_clip,
                )

                _z_part = fm8_partitioned_zscore_clip(
                    h_raw,
                    fm8_partition_ids=fm8_partition_ids,
                    mask=_vp_pre.unsqueeze(-1),
                    clip_val=8.0,
                )
                if single_part_legacy_parity:
                    _p_single = _vp_pre.all() & (_ps_pre == _ps_pre[:1]).all()
                    _z_single = fused_cross_sectional_zscore_clip(
                        torch.where(_p_single, h_raw, torch.zeros_like(h_raw)),
                        clip_val=8.0,
                        use_triton=bool(mc.use_fused_blackwell_kernels and h_raw.is_cuda),
                    )
                    h_raw = h_raw + 0.05 * torch.where(_p_single, _z_single, _z_part)
                else:
                    h_raw = h_raw + 0.05 * _z_part
                h_raw = torch.where(_vp_pre.unsqueeze(-1), h_raw, torch.zeros_like(h_raw))
            else:
                h_raw = h_raw + 0.05 * fused_cross_sectional_zscore_clip(
                    h_raw,
                    clip_val=8.0,
                    use_triton=bool(mc.use_fused_blackwell_kernels and h_raw.is_cuda),
                )
        return h_raw, mod_mask, ctx, regime_vec, f_diag

    def _wrapped_forward_session(
        self_m: nn.Module,
        batch: dict[str, torch.Tensor],
        state: dict[str, object] | None = None,
        *,
        enable_early_exit: bool | None = None,
        **kwargs: object,
    ) -> dict[str, object]:
        prices = batch["prices"]
        n_assets = int(prices.shape[0])
        if n_assets == 0:
            return _build_empty_session_output(
                self_m, device=prices.device, dtype=prices.dtype, state=state
            )
        clean_batch = _sanitize_batch_modalities(batch, max_staleness_days=cfg.max_staleness_days)
        sbox = self_m._mm_3mem_state_box  # type: ignore[attr-defined]
        sbox["in_forward"] = True
        sbox["last_diag"] = None
        try:
            if orig_fs_bound:
                out = orig_fs_fn(
                    self_m, clean_batch, state=state, enable_early_exit=enable_early_exit, **kwargs
                )
            else:
                out = orig_fs_fn(
                    clean_batch, state=state, enable_early_exit=enable_early_exit, **kwargs
                )
            last_d = sbox["last_diag"]
        finally:
            sbox["in_forward"] = False
            sbox["last_diag"] = None
        return _attach_diag_to_output(
            out, last_d, device=prices.device, dtype=prices.dtype, n_assets=n_assets
        )

    model._encode_modalities = types.MethodType(_wrapped_encode_modalities, model)  # type: ignore[method-assign]
    model._encode_pre_memory = types.MethodType(_wrapped_encode_pre_memory, model)  # type: ignore[method-assign]
    model.forward_session = types.MethodType(_wrapped_forward_session, model)  # type: ignore[method-assign]
    model.mm_frontier_adapter = frontier  # type: ignore[assignment]

    def _detach() -> None:
        restore_bypassed_3m()
        model._encode_modalities = orig_encode  # type: ignore[method-assign]
        model._encode_pre_memory = orig_encode_pre  # type: ignore[method-assign]
        model.forward_session = orig_forward_session  # type: ignore[method-assign]
        if hasattr(model, "_mm_3mem_state_box"):
            delattr(model, "_mm_3mem_state_box")
        if hasattr(model, "mm_frontier_adapter"):
            delattr(model, "mm_frontier_adapter")
        if added_slot_fund and hasattr(model, "mm_frontier_slot_fund"):
            delattr(model, "mm_frontier_slot_fund")
        if added_slot_macro and hasattr(model, "mm_frontier_slot_macro"):
            delattr(model, "mm_frontier_slot_macro")

    return frontier, slot_encoders, _detach


def attach_multimodal_frontier_to_model(
    model: nn.Module,
    family: str,
    *,
    arm: str = "MM3_full_cm_align_drop",
    config: MultimodalFrontierConfig | None = None,
    upgrade_slot_encoders: bool = True,
) -> MultimodalFrontierAttachmentHandle:
    """Non-invasively attach Frontier Multimodal Fusion onto F1, F2, F3, F4, or 3-Mem v3/v4.

    Zero edits to existing `src/` files; returns a reversible `MultimodalFrontierAttachmentHandle`.
    """
    if hasattr(model, "mm_frontier_adapter"):
        raise RuntimeError(
            "MultimodalFrontier adapter is already attached; call handle.detach() first"
        )

    fam_norm = str(family).strip().lower()
    fam_aliases = {
        "f1": "titans_original",
        "titans_original": "titans_original",
        "f2": "holographic_brain",
        "holographic_brain": "holographic_brain",
        "f3": "mmarrs_titan",
        "mmarrs_titan": "mmarrs_titan",
        "f4": "titans_cognitive_core",
        "titans_cognitive_core": "titans_cognitive_core",
        "3mem": "mars_titan_3mem",
        "3mem_m5": "mars_titan_3mem",
        "3mem_m7": "mars_titan_3mem",
        "mars_titan_3mem": "mars_titan_3mem",
        "mars_titan_3mem_v3": "mars_titan_3mem",
        "mars_titan_3mem_v4": "mars_titan_3mem",
    }
    if fam_norm not in fam_aliases:
        raise ValueError(
            f"Unknown family {family!r}; expected one of {tuple(sorted(set(fam_aliases.values())))}"
        )
    resolved_fam = fam_aliases[fam_norm]
    if hasattr(model, "_encode_pre_memory") and hasattr(model, "memory_bank"):
        resolved_fam = "mars_titan_3mem"

    mc = getattr(model, "config", None)
    hidden_dim = int(getattr(mc, "hidden_dim", 128))
    resolved_arm = _resolve_arm_key(arm)
    eff_cfg = (
        config
        if config is not None
        else MultimodalFrontierConfig.from_arm(resolved_arm, hidden_dim=hidden_dim)
    )
    if eff_cfg.hidden_dim != hidden_dim:
        raise ValueError(
            f"Config hidden_dim ({eff_cfg.hidden_dim}) != model hidden_dim ({hidden_dim})"
        )

    base_params = sum(p.numel() for p in model.parameters())

    if resolved_fam == "mars_titan_3mem":
        frontier, slot_encs, detach_fn = _attach_3mem_v3_v4(
            model, eff_cfg, upgrade_slot_encoders=upgrade_slot_encoders
        )
    elif resolved_fam == "holographic_brain":
        frontier, slot_encs, detach_fn = _attach_f2_neuro_brain(
            model, eff_cfg, upgrade_slot_encoders=upgrade_slot_encoders
        )
    else:
        frontier, slot_encs, detach_fn = _attach_mmarrs_family(
            model, resolved_fam, eff_cfg, upgrade_slot_encoders=upgrade_slot_encoders
        )

    total_params = sum(p.numel() for p in model.parameters())
    frontier_params = sum(p.numel() for p in frontier.parameters()) + sum(
        p.numel() for enc in slot_encs.values() for p in enc.parameters()
    )
    added_params = total_params - base_params
    overhead_pct = 100.0 * float(added_params) / float(max(base_params, 1))

    return MultimodalFrontierAttachmentHandle(
        model=model,
        family=resolved_fam,
        arm=resolved_arm,
        config=eff_cfg,
        base_params=int(base_params),
        frontier_params=int(frontier_params),
        added_params=int(added_params),
        total_params=int(total_params),
        param_overhead_pct=float(overhead_pct),
        frontier_module=frontier,
        slot_encoders=slot_encs,
        _detach_fn=detach_fn,
    )

"""TDD Test Suite for Frontier Extreme-Quality Multimodal Fusion (`multimodal_frontier_sota.py`).

Verifies every mathematical, numerical, causality, missingness-immunity, and Blackwell
(`sm_120`/`sm_121`) invariant across all 5 modalities (`prices`, `fundamentals`, `macro`, `news`,
`charts`) and ALL 5 MARS-TITAN architectures (`F1 t15b_full_v2`, `F2 nb_v2_fhrr_lgn_pi`,
`F3 v14c_tied_xasset_cf`, `F4 cog_v2_10tools_soft_k3`, and Crown-Jewel 3-Memory Causal
MARS-TITAN v4 `M5`/`M7`):

  (a) Bit-exact `0.0` masked-modality & masked-slot sensitivity (changing masked News/Fund/Macro
      values or unobserved slots to `±1e6` or `NaN` yields exact `0.0` output diff & `0.0` grad!).
  (b) `0` NaNs across `50% / 90% / 100%` auxiliary drop, `100%` total drop, and `N in {0, 1, 16}`.
  (c) Provable continuous staleness decay monotonicity (`age=0` gets strictly higher attention
      weight & precision than `age=60`, both at init and after gradient updates; News decays faster
      than Fundamentals at init).
  (d) Cross-modal confirmation (`h_a * h_b`) vs contradiction (`|h_a - h_b|` & gated bilinear)
      produces exact `0.0` on missing pairs (`obs_a * obs_b == 0`) and distinct live gradients;
      Macro -> Asset FiLM is exact zero-init identity with live step-0 gradients.
  (e) `CausalCrossModalContrastiveAligner` (`L_cm_align`) has live non-zero grads on dual-observed
      sessions, skips safely (`0.0` exact, `0` NaNs) when `0` or `1` dual-observed assets exist
      (like `CN_2013`), distills via Modality-Dropout Consistency on both US & CN, and incurs
      ZERO inference overhead in `eval()`.
  (f) `audit_zero_host_syncs == 0`, zero runtime `torch.tensor()` allocations outside `__init__`,
      exact `0.0` zero-lookahead causality, BF16/FP32/FP64 parity, and fast CUDA latency/VRAM
      microbenchmark.
"""

from __future__ import annotations

import ast
import contextlib
import copy
import math
import time
from collections.abc import Iterator
from pathlib import Path

import pytest
import torch
from torch import nn

from mars_titan.models.mmarrs.autotuner_sota import build_sota_optimizer
from mars_titan.models.mmarrs.blackwell_kernels import audit_zero_host_syncs
from mars_titan.models.mmarrs.mars_titan_3mem_sota import build_mars_titan_3mem_v3
from mars_titan.models.mmarrs.model import build_family_model
from mars_titan.models.mmarrs.multimodal_frontier_sota import (
    CHART_IDX,
    DEFAULT_CROSS_MODAL_PAIRS,
    FUND_IDX,
    MACRO_IDX,
    MODALITY_NAMES,
    MULTIMODAL_FRONTIER_ARMS,
    NEWS_IDX,
    PRICE_IDX,
    CausalCrossModalContrastiveAligner,
    ContinuousStalenessKernel,
    ContinuousStalenessModalityEncoder,
    CrossModalContradictionAndConfirmationBlock,
    EvidentialPrecisionMultimodalFusion,
    MultimodalFrontierAttachmentHandle,
    MultimodalFrontierConfig,
    MultimodalFrontierModule,
    attach_multimodal_frontier_to_model,
    featurize_batch_preserving_slot_masks,
)
from mars_titan.models.mmarrs.wave4_innovations_sota import ScheduleFreeMuonOptimizer

_SRC_PATH = (
    Path(__file__).resolve().parents[2]
    / "src"
    / "mars_titan"
    / "models"
    / "mmarrs"
    / "multimodal_frontier_sota.py"
)

_TINY_DIMS: dict[str, int] = dict(
    prices_dim=16,
    fundamentals_dim=19,
    macro_dim=12,
    news_dim=9,
    charts_dim=14,
    physics_dim=16,
    context_dim=8,
    exposures_dim=4,
    rmt_dim=5,
)


@contextlib.contextmanager
def _forbid_runtime_host_syncs() -> Iterator[None]:
    """Runtime monkeypatch banning `.item()`, `.cpu()`, `.tolist()`, and `.numpy()`."""
    orig_item = torch.Tensor.item
    orig_cpu = torch.Tensor.cpu
    orig_tolist = torch.Tensor.tolist
    orig_numpy = torch.Tensor.numpy

    def _fail(name: str):
        def _blocked(self, *args, **kwargs):
            raise AssertionError(f"Forbidden runtime host-sync call: Tensor.{name}()")

        return _blocked

    torch.Tensor.item = _fail("item")  # type: ignore[method-assign]
    torch.Tensor.cpu = _fail("cpu")  # type: ignore[method-assign]
    torch.Tensor.tolist = _fail("tolist")  # type: ignore[method-assign]
    torch.Tensor.numpy = _fail("numpy")  # type: ignore[method-assign]
    try:
        yield
    finally:
        torch.Tensor.item = orig_item  # type: ignore[method-assign]
        torch.Tensor.cpu = orig_cpu  # type: ignore[method-assign]
        torch.Tensor.tolist = orig_tolist  # type: ignore[method-assign]
        torch.Tensor.numpy = orig_numpy  # type: ignore[method-assign]


def _make_synthetic_batch(
    n_assets: int = 16,
    *,
    dims: dict[str, int] | None = None,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.float32,
    seed: int = 42,
    fund_rate: float = 0.75,
    news_rate: float = 0.50,
    chart_rate: float = 0.85,
    macro_present: bool = True,
) -> dict[str, torch.Tensor]:
    """Build a realistic 5-modality session batch with partial presence, ages, and slot masks."""
    d = dims or _TINY_DIMS
    gen = torch.Generator(device="cpu").manual_seed(seed)
    dev = torch.device(device)

    prices = torch.randn((n_assets, d["prices_dim"]), generator=gen, dtype=dtype)
    fundamentals = torch.randn((n_assets, d["fundamentals_dim"]), generator=gen, dtype=dtype)
    macro_vec = torch.randn((1, d["macro_dim"]), generator=gen, dtype=dtype)
    macro = macro_vec.expand(n_assets, -1).clone()
    news = torch.randn((n_assets, d["news_dim"]), generator=gen, dtype=dtype)
    charts = torch.randn((n_assets, d["charts_dim"]), generator=gen, dtype=dtype)
    physics = torch.randn((n_assets, d["physics_dim"]), generator=gen, dtype=dtype)
    ctx = torch.randn((n_assets, d["context_dim"]), generator=gen, dtype=dtype)
    exposures = torch.randn((n_assets, d["exposures_dim"]), generator=gen, dtype=dtype)
    rmt = torch.randn((n_assets, d["rmt_dim"]), generator=gen, dtype=dtype)

    mod_mask = torch.zeros((n_assets, 5), dtype=dtype)
    if n_assets > 0:
        mod_mask[:, PRICE_IDX] = 1.0
        mod_mask[:, FUND_IDX] = (torch.rand(n_assets, generator=gen) < fund_rate).to(dtype)
        mod_mask[:, MACRO_IDX] = 1.0 if macro_present else 0.0
        mod_mask[:, NEWS_IDX] = (torch.rand(n_assets, generator=gen) < news_rate).to(dtype)
        mod_mask[:, CHART_IDX] = (torch.rand(n_assets, generator=gen) < chart_rate).to(dtype)
        if n_assets >= 4:
            # Guarantee at least one all-observed row and one news/fund-missing row
            mod_mask[0, :] = 1.0 if macro_present else torch.tensor([1.0, 1.0, 0.0, 1.0, 1.0])
            mod_mask[1, FUND_IDX] = 0.0
            mod_mask[1, NEWS_IDX] = 0.0

    mod_age = torch.zeros((n_assets, 5), dtype=dtype)
    if n_assets > 0:
        mod_age[:, FUND_IDX] = torch.rand(n_assets, generator=gen, dtype=dtype) * 120.0
        mod_age[:, NEWS_IDX] = torch.rand(n_assets, generator=gen, dtype=dtype) * 20.0
        mod_age[:, MACRO_IDX] = torch.rand(n_assets, generator=gen, dtype=dtype) * 15.0
        mod_age = mod_age * mod_mask

    fund_obs = (torch.rand((n_assets, d["fundamentals_dim"]), generator=gen) > 0.25).to(dtype)
    macro_obs = (torch.rand((n_assets, d["macro_dim"]), generator=gen) > 0.15).to(dtype)
    if n_assets >= 2:
        fund_obs[0, :3] = 0.0  # guaranteed masked slots on a present fundamental row
        macro_obs[0, :2] = 0.0

    y_ret = torch.randn((n_assets, 6), generator=gen, dtype=dtype) * 0.02
    vol = torch.full((n_assets,), 0.02, dtype=dtype)
    adv = torch.full((n_assets,), 1e7, dtype=dtype)
    asset_ids = torch.arange(100, 100 + n_assets, dtype=torch.long)

    batch = dict(
        prices=prices,
        fundamentals=fundamentals,
        macro=macro,
        news=news,
        charts=charts,
        physics_v4=physics,
        high_snr_context=ctx,
        exposures=exposures,
        rmt_loadings=rmt,
        modality_mask=mod_mask,
        modality_age=mod_age,
        fundamentals_obs_mask=fund_obs,
        macro_obs_mask=macro_obs,
        target_returns=y_ret,
        realized_vol=vol,
        adv_usd=adv,
        asset_ids=asset_ids,
        horizon_mask=torch.ones(6, dtype=dtype),
    )
    return {k: v.to(device=dev) for k, v in batch.items()}


def _apply_aux_drop(
    batch: dict[str, torch.Tensor], drop_rate: float, seed: int = 77
) -> dict[str, torch.Tensor]:
    """Drop `drop_rate` of auxiliary modalities (`fundamentals`, `macro`, `news`, `charts`)."""
    out = {k: v.clone() for k, v in batch.items()}
    n = int(out["prices"].shape[0])
    if n == 0 or drop_rate <= 0.0:
        return out
    dev = out["prices"].device
    dt = out["prices"].dtype
    mm = out["modality_mask"].clone()
    if drop_rate >= 0.999:
        mm[:, 1:] = 0.0
        for key in ("fundamentals", "macro", "news", "charts"):
            out[key] = torch.zeros_like(out[key])
        out["modality_mask"] = mm
        return out
    gen = torch.Generator(device="cpu").manual_seed(seed)
    keep = (torch.rand((n, 4), generator=gen) >= drop_rate).to(device=dev, dtype=dt)
    mm[:, 1:] = mm[:, 1:] * keep
    out["modality_mask"] = mm
    for key, col in (("fundamentals", 0), ("macro", 1), ("news", 2), ("charts", 3)):
        out[key] = out[key] * keep[:, col : col + 1]
    return out


# ---------------------------------------------------------------------------
# 1. ContinuousStalenessKernel & ContinuousStalenessModalityEncoder
# ---------------------------------------------------------------------------


def test_continuous_staleness_kernel_and_encoder_slot_isolation_and_decay_rates() -> None:
    """Verify multi-timescale decay ordering, bit-exact masked-slot 0-diff/0-grad, and N=0/1."""
    torch.manual_seed(11)
    assert MODALITY_NAMES == ("prices", "fundamentals", "macro", "news", "charts")
    assert DEFAULT_CROSS_MODAL_PAIRS == ((0, 3), (0, 1), (4, 0))

    kern = ContinuousStalenessKernel(n_modalities=5, n_timescales=4)
    mask = torch.ones((4, 5))
    ages = torch.tensor(
        [
            [0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 14.0, 14.0, 14.0, 0.0],
            [0.0, 60.0, 60.0, 60.0, 0.0],
            [0.0, 180.0, 180.0, 180.0, 0.0],
        ]
    )
    k_out = kern(ages, mask)
    fresh = k_out["freshness"]
    log_f = k_out["log_freshness"]
    assert fresh.shape == (4, 5)
    assert k_out["decay_basis"].shape == (4, 5, 4)

    # Exact 1.0 freshness at age=0, strictly monotonically decreasing with age
    fresh_d = fresh.detach()
    assert torch.allclose(fresh_d[0], torch.ones(5), atol=1e-6)
    assert torch.allclose(log_f.detach()[0], torch.zeros(5), atol=1e-6)
    assert float(fresh_d[0, NEWS_IDX]) > float(fresh_d[1, NEWS_IDX]) > float(fresh_d[2, NEWS_IDX])
    assert float(fresh_d[0, FUND_IDX]) > float(fresh_d[1, FUND_IDX]) > float(fresh_d[2, FUND_IDX])
    # Domain prior at init: News decays STRICTLY faster than Fundamentals at age=14d & 60d!
    assert float(fresh_d[1, NEWS_IDX]) < float(fresh_d[1, FUND_IDX])
    assert float(fresh_d[2, NEWS_IDX]) < float(fresh_d[2, FUND_IDX])

    # Encoder exact 0.0 masked-slot AND masked-modality sensitivity (NaN / ±1e6)
    enc = ContinuousStalenessModalityEncoder(
        prices_dim=16,
        fundamentals_dim=19,
        macro_dim=12,
        news_dim=9,
        charts_dim=14,
        hidden_dim=32,
    )
    batch_clean = _make_synthetic_batch(n_assets=12, seed=12)
    tokens_clean, mask_clean, enc_diag = enc(batch_clean)
    assert tokens_clean.shape == (12, 5, 32)
    assert mask_clean.shape == (12, 5)
    assert torch.isfinite(tokens_clean).all()
    assert "freshness" in enc_diag and "decay_basis" in enc_diag

    # Corrupt masked modalities AND unobserved slots with NaN and ±1e6
    batch_corrupt = {k: v.clone() for k, v in batch_clean.items()}
    mm = batch_corrupt["modality_mask"]
    f_obs = batch_corrupt["fundamentals_obs_mask"]

    batch_corrupt["fundamentals"] = batch_corrupt["fundamentals"].clone().requires_grad_(True)
    batch_corrupt["news"] = batch_corrupt["news"].clone().requires_grad_(True)
    batch_corrupt["macro"] = batch_corrupt["macro"].clone().requires_grad_(True)

    with torch.no_grad():
        # Corrupt masked fundamental modality rows AND masked slots on present rows
        f_bad_mask = (mm[:, FUND_IDX : FUND_IDX + 1] < 0.5) | (f_obs < 0.5)
        batch_corrupt["fundamentals"][f_bad_mask] = 1e6
        # Inject NaN into first masked fundamental slot
        batch_corrupt["fundamentals"][0, 0] = float("nan")
        batch_corrupt["fundamentals"][1, :] = float("nan")
        # Corrupt masked news rows with -1e6 and NaN
        news_absent = mm[:, NEWS_IDX] < 0.5
        batch_corrupt["news"][news_absent] = -1e6
        batch_corrupt["news"][1, 0] = float("nan")
        # Corrupt masked macro slots with NaN
        batch_corrupt["macro"][0, 0] = float("nan")
        batch_corrupt["macro"][0, 1] = 1e6
        # Corrupt masked modality ages with NaN and 1e6
        batch_corrupt["modality_age"][1, FUND_IDX] = float("nan")
        batch_corrupt["modality_age"][1, NEWS_IDX] = 1e6

    tokens_corrupt, _, _ = enc(batch_corrupt)
    assert torch.equal(tokens_corrupt.detach(), tokens_clean.detach())
    tokens_corrupt.sum().backward()
    assert batch_corrupt["fundamentals"].grad is not None
    assert torch.isfinite(batch_corrupt["fundamentals"].grad).all()
    assert torch.all(batch_corrupt["fundamentals"].grad[f_bad_mask] == 0.0)
    assert batch_corrupt["news"].grad is not None
    assert torch.isfinite(batch_corrupt["news"].grad).all()
    assert torch.all(batch_corrupt["news"].grad[news_absent] == 0.0)
    assert batch_corrupt["macro"].grad is not None
    assert torch.isfinite(batch_corrupt["macro"].grad).all()
    assert float(batch_corrupt["macro"].grad[0, 0]) == 0.0
    assert float(batch_corrupt["macro"].grad[0, 1]) == 0.0

    # Also test packed encoded_v31_78 (26 x 3) & encoded_v31_420 (140 x 3) + N=0 & N=1
    enc_v31 = ContinuousStalenessModalityEncoder(
        prices_dim=16, fundamentals_dim=78, macro_dim=420, news_dim=8, charts_dim=8, hidden_dim=32
    )
    for n_edge in (0, 1):
        b_edge = _make_synthetic_batch(
            n_assets=n_edge,
            dims=dict(_TINY_DIMS, fundamentals_dim=78, macro_dim=420, news_dim=8, charts_dim=8),
            seed=19 + n_edge,
        )
        t_edge, m_edge, _ = enc_v31(b_edge)
        assert t_edge.shape == (n_edge, 5, 32)
        assert m_edge.shape == (n_edge, 5)
        assert torch.isfinite(t_edge).all()


# ---------------------------------------------------------------------------
# 2. CrossModalContradictionAndConfirmationBlock
# ---------------------------------------------------------------------------


def test_cross_modal_contradiction_and_confirmation_masking_distinct_grads_and_film() -> None:
    """Verify exact 0.0 on missing pairs, distinct confirm/contra grads, and Macro FiLM."""
    torch.manual_seed(21)
    n_assets, d = 16, 32
    block = CrossModalContradictionAndConfirmationBlock(hidden_dim=d, n_modalities=5)

    # 1) Missing pair masking: if obs_a * obs_b == 0 -> exact 0.0 delta & exact 0.0 grad!
    tok_base = torch.randn(n_assets, 5, d)
    mask = torch.ones(n_assets, 5)
    # Row 0: News missing -> Price<->News missing
    mask[0, NEWS_IDX] = 0.0
    # Row 1: Fund missing -> Price<->Fund missing
    mask[1, FUND_IDX] = 0.0
    # Row 2: ALL aux missing -> ALL 3 pairs missing -> interaction_delta == exact 0.0!
    mask[2, 1:] = 0.0
    # Row 3: Macro missing -> Macro FiLM must be exact identity!
    mask[3, MACRO_IDX] = 0.0

    fused_in = torch.randn(n_assets, d)
    out_clean, diag_clean = block(tok_base, mask, fused_in=fused_in)
    assert out_clean.shape == (n_assets, d)
    assert torch.isfinite(out_clean).all()

    # Row 2 has all pairs missing AND macro missing -> output must equal fused_in bit-exactly!
    assert torch.equal(out_clean[2], fused_in[2])
    assert torch.all(diag_clean["pair_confirmation"][2] == 0.0)
    assert torch.all(diag_clean["pair_contradiction"][2] == 0.0)
    assert float(diag_clean["pair_confirmation"].detach()[0, 0]) == 0.0  # pair 0 = Price<->News
    assert float(diag_clean["pair_contradiction"].detach()[0, 0]) == 0.0
    assert float(diag_clean["pair_confirmation"].detach()[1, 1]) == 0.0  # pair 1 = Price<->Fund

    # Mutate masked entries to ±1e6 and NaN -> exact 0.0 output diff and exact 0.0 grad!
    tok_bad = tok_base.clone().requires_grad_(True)
    with torch.no_grad():
        tok_bad[0, NEWS_IDX] = float("nan")
        tok_bad[1, FUND_IDX] = 1e6
        tok_bad[2, 1:] = -1e6
        tok_bad[2, NEWS_IDX] = float("nan")
        tok_bad[3, MACRO_IDX] = float("nan")

    out_bad, _ = block(tok_bad, mask, fused_in=fused_in)
    assert torch.equal(out_bad.detach(), out_clean.detach())
    out_bad.sum().backward()
    assert tok_bad.grad is not None and torch.isfinite(tok_bad.grad).all()
    assert torch.all(tok_bad.grad[0, NEWS_IDX] == 0.0)
    assert torch.all(tok_bad.grad[1, FUND_IDX] == 0.0)
    assert torch.all(tok_bad.grad[2, 1:] == 0.0)
    assert torch.all(tok_bad.grad[3, MACRO_IDX] == 0.0)

    # 2) Macro FiLM is exact identity at init AND gets live non-zero step-0 grads!
    block.zero_grad(set_to_none=True)
    tok_m1 = tok_base.clone()
    tok_m2 = tok_base.clone()
    tok_m2[:, MACRO_IDX] = tok_m2[:, MACRO_IDX] * 5.0 + 3.0
    mask_all = torch.ones(n_assets, 5)
    o_m1, _ = block(tok_m1, mask_all, fused_in=fused_in)
    o_m2, _ = block(tok_m2, mask_all, fused_in=fused_in)
    assert torch.allclose(o_m1, o_m2, atol=1e-6), "Macro FiLM must be identity at init!"
    o_m1.pow(2).mean().backward()
    assert block.macro_film.weight.grad is not None
    assert float(block.macro_film.weight.grad.abs().max()) > 1e-6

    # 3) Confirmation (aligned) vs Contradiction (opposed) produce distinct signals & live grads!
    block.zero_grad(set_to_none=True)
    shared = torch.randn(n_assets, d)
    tok_confirm = torch.zeros(n_assets, 5, d)
    tok_confirm[:, PRICE_IDX] = shared
    tok_confirm[:, NEWS_IDX] = shared
    tok_confirm[:, FUND_IDX] = shared
    tok_confirm[:, CHART_IDX] = shared

    tok_contra = tok_confirm.clone()
    tok_contra[:, NEWS_IDX] = -shared
    tok_contra[:, FUND_IDX] = -shared
    tok_contra[:, CHART_IDX] = -shared

    # Use symmetric pair projections to compare aligned vs opposed cleanly
    d_confirm, diag_cf = block(tok_confirm, mask_all)
    d_contra, diag_ct = block(tok_contra, mask_all)
    assert float((d_confirm - d_contra).detach().abs().mean()) > 1e-3

    # Distinct gradient signatures on confirmation vs contradiction branches
    g_cf = torch.autograd.grad(d_confirm.pow(2).mean(), list(block.pair_blocks[0].parameters()))
    g_ct = torch.autograd.grad(d_contra.pow(2).mean(), list(block.pair_blocks[0].parameters()))
    assert all(torch.isfinite(g).all() for g in g_cf)
    assert all(torch.isfinite(g).all() for g in g_ct)
    grad_diff = sum(float((a - b).abs().sum()) for a, b in zip(g_cf, g_ct, strict=True))
    assert grad_diff > 1e-3


# ---------------------------------------------------------------------------
# 3. EvidentialPrecisionMultimodalFusion
# ---------------------------------------------------------------------------


def test_evidential_precision_fusion_monotonic_freshness_uncertainty_and_drop_stress() -> None:
    """Verify freshness monotonicity (init + trained), bounded -inf log_prec, confidence, 0 NaNs."""
    torch.manual_seed(31)
    n_assets, d = 24, 32
    fusion = EvidentialPrecisionMultimodalFusion(
        hidden_dim=d,
        n_modalities=5,
        n_heads=4,
        use_cross_modal_interactions=True,
        use_macro_film=True,
    )

    core = torch.randn(n_assets, d)
    tokens = torch.randn(n_assets, 5, d)
    mask = torch.ones(n_assets, 5)
    mask[:4, 1:] = 0.0  # 100% aux drop
    mask[4:8, :] = 0.0  # 100% ALL modality drop
    ages = torch.zeros(n_assets, 5)
    ages[:, FUND_IDX] = 30.0
    ages[:, NEWS_IDX] = 5.0

    fused, diag = fusion(tokens, mask, core, modality_age=ages)
    assert fused.shape == (n_assets, d)
    assert torch.isfinite(fused).all()

    # Log-precision strictly masked to -inf when absent, bounded finite FP32 when present
    lp = diag["log_precision"]
    prec = diag["precision"]
    assert torch.all(torch.isneginf(lp[mask < 0.5]))
    assert torch.isfinite(lp[mask > 0.5]).all()
    assert torch.all(prec[mask < 0.5] == 0.0)
    assert torch.all(prec[mask > 0.5] > 0.0)

    # 100% ALL modality drop -> exact 1.0 attention weight on core anchor, 0 NaNs!
    attn = diag["attn_weights"]  # [N, M + 1]
    assert torch.allclose(attn[4:8, 0], torch.ones(4), atol=1e-6)
    assert torch.allclose(attn[4:8, 1:], torch.zeros(4, 5), atol=1e-6)

    # Bit-exact 0.0 sensitivity & 0.0 grad to ±1e6 / NaN in masked modalities & masked ages!
    tok_poison = tokens.clone().requires_grad_(True)
    age_poison = ages.clone()
    with torch.no_grad():
        tok_poison[mask < 0.5] = 1e6
        tok_poison[0, NEWS_IDX] = float("nan")
        tok_poison[4, PRICE_IDX] = float("nan")
        age_poison[mask < 0.5] = float("nan")
    fused_p, _ = fusion(tok_poison, mask, core, modality_age=age_poison)
    assert torch.equal(fused_p.detach(), fused.detach())
    fused_p.sum().backward()
    assert tok_poison.grad is not None and torch.isfinite(tok_poison.grad).all()
    assert torch.all(tok_poison.grad[mask < 0.5] == 0.0)

    # Freshness decay monotonicity: age=0 gets STRICTLY higher attention weight than age=60
    # BOTH at initialization AND after 10 training gradient steps!
    def _check_freshness_monotonicity(mod: EvidentialPrecisionMultimodalFusion) -> None:
        tok_same = torch.randn(8, 5, d)
        core_same = torch.randn(8, d)
        m_full = torch.ones(8, 5)
        age_fresh = torch.zeros(8, 5)
        age_stale = torch.zeros(8, 5)
        age_stale[:, NEWS_IDX] = 60.0
        age_stale[:, FUND_IDX] = 60.0
        with torch.no_grad():
            _, d_fr = mod(tok_same, m_full, core_same, modality_age=age_fresh)
            _, d_st = mod(tok_same, m_full, core_same, modality_age=age_stale)
        # Column m+1 in attn_weights corresponds to modality m (col 0 is core anchor)
        w_news_fr = float(d_fr["attn_weights"][:, 1 + NEWS_IDX].mean())
        w_news_st = float(d_st["attn_weights"][:, 1 + NEWS_IDX].mean())
        w_fund_fr = float(d_fr["attn_weights"][:, 1 + FUND_IDX].mean())
        w_fund_st = float(d_st["attn_weights"][:, 1 + FUND_IDX].mean())
        assert w_news_fr > w_news_st, f"News age=0 ({w_news_fr}) <= age=60 ({w_news_st})"
        assert w_fund_fr > w_fund_st, f"Fund age=0 ({w_fund_fr}) <= age=60 ({w_fund_st})"
        assert float(d_fr["precision"][:, NEWS_IDX].mean()) > float(
            d_st["precision"][:, NEWS_IDX].mean()
        )

    _check_freshness_monotonicity(fusion)
    opt = torch.optim.AdamW(fusion.parameters(), lr=1e-2)
    for _step_i in range(10):
        opt.zero_grad(set_to_none=True)
        out_s, d_s = fusion(tokens, mask, core, modality_age=ages)
        target = torch.randn_like(out_s) * 0.1
        loss = (out_s - target).pow(2).mean() + 0.05 * d_s["multimodal_epistemic_risk"].mean()
        loss.backward()
        opt.step()
    _check_freshness_monotonicity(fusion)

    # Epistemic confidence & missingness uncertainty monotonicity across 0/50/90/100% drop
    conf_means: list[float] = []
    for drop_r in (0.0, 0.5, 0.9, 1.0):
        m_d = torch.ones(32, 5)
        if drop_r >= 0.999:
            m_d[:, 1:] = 0.0
        elif drop_r > 0.0:
            g_d = torch.Generator().manual_seed(100)
            m_d[:, 1:] = (torch.rand(32, 4, generator=g_d) >= drop_r).float()
        t_d = torch.randn(32, 5, d)
        c_d = torch.randn(32, d)
        out_d, diag_d = fusion(t_d, m_d, c_d)
        assert torch.isfinite(out_d).all()
        conf_d = diag_d["multimodal_confidence"]
        assert torch.isfinite(conf_d).all()
        assert torch.all((conf_d >= 0.0) & (conf_d <= 1.0))
        conf_means.append(float(conf_d.detach().mean()))
    assert conf_means[0] > conf_means[1] > conf_means[2] > conf_means[3], (
        f"Confidence not monotonic: {conf_means}"
    )

    # Equal-coverage disagreement test: contradictory modalities lower confidence vs aligned!
    shared_v = torch.randn(16, d)
    tok_al = shared_v.unsqueeze(1).expand(16, 5, d).clone()
    tok_op = tok_al.clone()
    tok_op[:, NEWS_IDX] = -shared_v
    tok_op[:, FUND_IDX] = -shared_v
    with torch.no_grad():
        _, d_al = fusion(tok_al, torch.ones(16, 5), shared_v)
        _, d_op = fusion(tok_op, torch.ones(16, 5), shared_v)
    assert float(d_op["epistemic_disagreement"].mean()) > float(
        d_al["epistemic_disagreement"].mean()
    )
    assert float(d_op["multimodal_confidence"].mean()) < float(
        d_al["multimodal_confidence"].mean()
    )

    # N=0 and N=1 edge cases
    for n_edge in (0, 1):
        o_e, d_e = fusion(
            torch.randn(n_edge, 5, d),
            torch.ones(n_edge, 5),
            torch.randn(n_edge, d),
            modality_age=torch.zeros(n_edge, 5),
        )
        assert o_e.shape == (n_edge, d) and torch.isfinite(o_e).all()
        assert d_e["multimodal_confidence"].shape == (n_edge,) and torch.isfinite(
            d_e["multimodal_confidence"]
        ).all()


# ---------------------------------------------------------------------------
# 4. CausalCrossModalContrastiveAligner (`L_cm_align`)
# ---------------------------------------------------------------------------


def test_causal_cross_modal_contrastive_aligner_grads_cn_skip_and_zero_eval_overhead() -> None:
    """Verify InfoNCE+Barlow live grads, CN 0-dual safe skip, dropout distillation, 0 eval cost."""
    torch.manual_seed(41)
    n_assets, d = 32, 32
    aligner = CausalCrossModalContrastiveAligner(hidden_dim=d, proj_dim=24, cm_align_weight=0.1)

    # 1) US-style dual-observed session: live non-zero grads & bit-exact non-dual isolation!
    aligner.train()
    tok_us = torch.randn(n_assets, 5, d, requires_grad=True)
    mask_us = torch.zeros(n_assets, 5)
    mask_us[:, PRICE_IDX] = 1.0
    mask_us[:, CHART_IDX] = 1.0
    mask_us[:20, FUND_IDX] = 1.0
    mask_us[:16, NEWS_IDX] = 1.0
    # Rows 20..31 have NO News and NO Fundamentals (non-dual-observed!)
    out_us = aligner(tok_us, mask_us)
    assert torch.isfinite(out_us["total"])
    assert float(out_us["total"].detach()) > 0.0
    assert float(out_us["loss_infonce"].detach()) > 0.0
    assert float(out_us["loss_barlow"].detach()) > 0.0
    out_us["total"].backward()
    assert tok_us.grad is not None and torch.isfinite(tok_us.grad).all()
    assert float(tok_us.grad[:20].abs().sum()) > 1e-5
    # Non-dual-observed rows 20..31 must receive EXACT 0.0 gradient!
    assert torch.all(tok_us.grad[20:] == 0.0)
    for name, p in aligner.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad grad on {name}"
        assert float(p.grad.abs().max()) > 1e-7, f"Zero grad on {name}"

    # Mutating non-dual rows 20..31 to NaN / ±1e6 yields bit-exact 0.0 loss diff!
    tok_us_poison = tok_us.detach().clone()
    tok_us_poison[20:, :] = float("nan")
    tok_us_poison[25:, :] = 1e6
    out_us_p = aligner(tok_us_poison, mask_us)
    assert torch.equal(out_us_p["total"].detach(), out_us["total"].detach())

    # 2) CN-style session: 0 dual-observed assets (News=0%, Fund=0%) -> exact 0.0 & 0 NaNs!
    for n_dual in (0, 1):
        tok_cn = torch.randn(n_assets, 5, d, requires_grad=True)
        mask_cn = torch.zeros(n_assets, 5)
        mask_cn[:, PRICE_IDX] = 1.0
        mask_cn[:, MACRO_IDX] = 1.0
        mask_cn[:, CHART_IDX] = 1.0
        if n_dual == 1:
            mask_cn[0, FUND_IDX] = 1.0
        out_cn = aligner(tok_cn, mask_cn)
        assert torch.isfinite(out_cn["total"])
        assert float(out_cn["total"].detach()) == 0.0
        assert float(out_cn["loss_infonce"].detach()) == 0.0
        assert float(out_cn["loss_barlow"].detach()) == 0.0
        out_cn["total"].backward()
        assert tok_cn.grad is None or torch.all(tok_cn.grad == 0.0)

    # 3) Modality-Dropout Consistency Loss: live grad into h_drop, 0 grad into teacher h_full!
    h_full = torch.randn(n_assets, d, requires_grad=True)
    h_drop = (h_full.detach() + 0.5 * torch.randn(n_assets, d)).requires_grad_(True)
    dropped_mask = torch.ones(n_assets, dtype=torch.bool)
    dropped_mask[:4] = False
    l_cons = aligner.compute_dropout_consistency_loss(h_full, h_drop, dropped_mask)
    assert torch.isfinite(l_cons) and float(l_cons.detach()) > 1e-4
    l_cons.backward()
    assert h_drop.grad is not None and float(h_drop.grad[4:].abs().sum()) > 1e-5
    assert torch.all(h_drop.grad[:4] == 0.0)
    # Teacher stop-gradient: h_full must receive exact 0.0 / None gradient!
    assert h_full.grad is None or torch.all(h_full.grad == 0.0)

    # 4) Full MultimodalFrontierModule on CN-style session (News=0, Fund=0, Charts=1, Macro=1):
    #    InfoNCE/Barlow skips cleanly while Modality-Dropout Consistency STILL gives live grads!
    cfg_mm3 = MultimodalFrontierConfig.from_arm("MM3_full_cm_align_drop", hidden_dim=d)
    mm_mod = MultimodalFrontierModule(cfg_mm3)
    mm_mod.train()
    tok_cn2 = torch.randn(n_assets, 5, d, requires_grad=True)
    core_cn2 = torch.randn(n_assets, d)
    mask_cn2 = torch.zeros(n_assets, 5)
    mask_cn2[:, PRICE_IDX] = 1.0
    mask_cn2[:, MACRO_IDX] = 1.0
    mask_cn2[:, CHART_IDX] = 1.0
    gen = torch.Generator().manual_seed(99)
    _, diag_cn_tr = mm_mod(tok_cn2, mask_cn2, core_cn2, generator=gen)
    assert float(diag_cn_tr["loss_infonce"].detach()) == 0.0
    assert float(diag_cn_tr["loss_drop_cons"].detach()) > 0.0
    assert float(diag_cn_tr["cm_align_loss"].detach()) > 0.0

    # 5) Zero inference overhead in eval() mode!
    mm_mod.eval()
    with torch.no_grad():
        _, diag_ev = mm_mod(tok_us.detach(), mask_us, core_cn2)
    assert float(diag_ev["cm_align_loss"]) == 0.0
    assert float(diag_ev["aligner_active"]) == 0.0


# ---------------------------------------------------------------------------
# 5. Non-Invasive Attachment Across ALL 5 Families (F1, F2, F3, F4, 3-Mem v4)
# ---------------------------------------------------------------------------

_FIVE_FAMILIES = [
    ("F1", "titans_original", "t15b_full_v2"),
    ("F2", "holographic_brain", "nb_v2_fhrr_lgn_pi"),
    ("F3", "mmarrs_titan", "v14c_tied_xasset_cf"),
    ("F4", "titans_cognitive_core", "cog_v2_10tools_soft_k3"),
    ("3MEM_M5", "mars_titan_3mem", "M5_mars_titan_v3_unified"),
    ("3MEM_M7", "mars_titan_3mem", "M7_mars_titan_v4_crown"),
]


def _build_any_family(family: str, variant: str, *, hidden_dim: int = 32) -> nn.Module:
    if family == "mars_titan_3mem":
        return build_mars_titan_3mem_v3(
            variant,
            market="US",
            hidden_dim=hidden_dim,
            norm_kind="rmsnorm",
            use_fused_blackwell_kernels=False,
            **_TINY_DIMS,
        )
    return build_family_model(
        variant,
        market="US",
        family=family,
        hidden_dim=hidden_dim,
        norm_kind="rmsnorm",
        **_TINY_DIMS,
    )


@pytest.mark.parametrize("tag,family,variant", _FIVE_FAMILIES)
def test_all_five_families_attach_mask_isolation_drop_stress_n0_causality_and_detach(
    tag: str, family: str, variant: str
) -> None:
    """All 5 families: attach/detach, 0.0 mask/slot diff, 0 NaNs at drop & N=0/1/16, causality."""
    torch.manual_seed(51)
    model = _build_any_family(family, variant, hidden_dim=32)
    base_params = sum(p.numel() for p in model.parameters())

    # 1) Verify all 4 arms attach cleanly and detach back to exact base_params
    for arm in MULTIMODAL_FRONTIER_ARMS:
        handle = attach_multimodal_frontier_to_model(model, family, arm=arm)
        assert isinstance(handle, MultimodalFrontierAttachmentHandle)
        assert handle.base_params == base_params
        assert handle.frontier_params > 0
        if family != "mmarrs_titan":
            assert handle.added_params > 0
        handle.detach()
        assert sum(p.numel() for p in model.parameters()) == base_params

    # 2) Attach full MM3_full_cm_align_drop arm and run full verification battery
    handle = attach_multimodal_frontier_to_model(
        model, family, arm="MM3_full_cm_align_drop"
    )
    model.eval()

    batch_clean = _make_synthetic_batch(n_assets=16, seed=61)
    with _forbid_runtime_host_syncs():
        with torch.no_grad():
            out_clean = model(batch_clean, state=None)

    for key in ("alpha", "pred_return", "final_hidden", "multimodal_confidence"):
        assert key in out_clean, f"{tag}: missing output key {key}"
        t = out_clean[key]
        assert isinstance(t, torch.Tensor) and torch.isfinite(t).all(), f"{tag}: non-finite {key}"

    # 3) Exact 0.0 masked-modality & masked-slot sensitivity (changing masked values to ±1e6 / NaN!)
    batch_poison = {k: v.clone() for k, v in batch_clean.items()}
    mm = batch_poison["modality_mask"]
    f_obs = batch_poison["fundamentals_obs_mask"]
    m_obs = batch_poison["macro_obs_mask"]
    batch_poison["fundamentals"][(mm[:, FUND_IDX : FUND_IDX + 1] < 0.5) | (f_obs < 0.5)] = 1e6
    batch_poison["fundamentals"][0, 0] = float("nan")
    batch_poison["fundamentals"][1, :] = float("nan")
    batch_poison["news"][mm[:, NEWS_IDX] < 0.5] = -1e6
    batch_poison["news"][1, 0] = float("nan")
    batch_poison["macro"][m_obs < 0.5] = float("nan")
    batch_poison["modality_age"][mm < 0.5] = float("nan")

    with _forbid_runtime_host_syncs():
        with torch.no_grad():
            out_poison = model(batch_poison, state=None)
    for key in ("alpha", "pred_return", "final_hidden", "multimodal_confidence"):
        diff = float((out_poison[key] - out_clean[key]).abs().max())
        assert diff == 0.0, f"{tag}: masked-modality/slot leak on {key}: max_diff={diff:.3e}"

    # 4) 0 NaNs across 50% / 90% / 100% aux drop AND N in {0, 1, 16}
    for rate in (0.5, 0.9, 1.0):
        b_drop = _apply_aux_drop(batch_clean, rate, seed=71 + int(rate * 100))
        with _forbid_runtime_host_syncs():
            with torch.no_grad():
                o_d = model(b_drop, state=None)
        assert torch.isfinite(o_d["alpha"]).all(), f"{tag}: NaN at drop={rate}"
        assert torch.isfinite(o_d["multimodal_confidence"]).all(), f"{tag}: NaN conf at drop={rate}"

    for n_edge in (0, 1, 16):
        b_edge = _make_synthetic_batch(n_assets=n_edge, seed=81 + n_edge)
        with _forbid_runtime_host_syncs():
            with torch.no_grad():
                o_e = model(b_edge, state=None)
        assert o_e["alpha"].shape[0] == n_edge and torch.isfinite(o_e["alpha"]).all()
        assert o_e["multimodal_confidence"].shape == (n_edge,)
        assert torch.isfinite(o_e["multimodal_confidence"]).all()

    # 5) Exact 0.0 zero-lookahead causality across 2 chronological sessions (t, t+1)
    b_t0 = _make_synthetic_batch(n_assets=16, seed=91)
    b_t1_a = _make_synthetic_batch(n_assets=16, seed=92)
    b_t1_b = _make_synthetic_batch(n_assets=16, seed=93)
    b_t1_b["target_returns"] = b_t1_b["target_returns"] * -10.0 + 0.5
    with torch.no_grad():
        out_t0_a = model(b_t0, state=None)
        _ = model(b_t1_a, state=out_t0_a["state"])
        out_t0_b = model(b_t0, state=None)
        _ = model(b_t1_b, state=out_t0_b["state"])
    assert torch.equal(out_t0_a["alpha"], out_t0_b["alpha"])

    # 6) Training backward pass: live grads on frontier + cm_align_loss + optimizer compatibility
    model.train()
    opt_sf = build_sota_optimizer(model, optimizer_type="schedule_free_adamw", lr=1e-3)
    opt_muon = ScheduleFreeMuonOptimizer(model, lr=1e-3, weight_decay=1e-2)
    assert len(opt_sf.param_groups) > 0 and len(opt_muon.param_groups) > 0

    with _forbid_runtime_host_syncs():
        out_tr = model(batch_clean, state=None)
        cm_loss = out_tr["cm_align_loss"]
        assert isinstance(cm_loss, torch.Tensor) and torch.isfinite(cm_loss)
        loss = out_tr["alpha"].pow(2).mean() + cm_loss
        loss.backward()

    dead_frontier = [
        name
        for name, p in handle.frontier_module.named_parameters()
        if p.requires_grad and (p.grad is None or not torch.isfinite(p.grad).all())
    ]
    assert dead_frontier == [], f"{tag}: missing/non-finite frontier grads: {dead_frontier}"
    live_frontier_grads = sum(
        1
        for p in handle.frontier_module.parameters()
        if p.grad is not None and torch.isfinite(p.grad).all() and float(p.grad.abs().max()) > 0.0
    )
    req_frontier = sum(1 for p in handle.frontier_module.parameters() if p.requires_grad)
    # At step 0, zero-init Macro FiLM leaves only `macro_norm.weight` with exact 0.0 grad
    assert live_frontier_grads >= req_frontier - 1, (
        f"{tag}: expected >= {req_frontier - 1} live grads, got {live_frontier_grads}"
    )

    # 7) Single-owner state_dict hygiene (no duplicate frontier keys) & strict reload parity
    sd = model.state_dict()
    frontier_sd_keys = [k for k in sd if "frontier.fusion." in k]
    assert frontier_sd_keys == [], f"{tag}: duplicate shim frontier keys in state_dict!"
    model.load_state_dict({k: v.detach().clone() for k, v in sd.items()}, strict=True)

    # 8) Verify featurize_batch_preserving_slot_masks retains NaN slot masks before imputation
    class _DummyImputingFeaturizer:
        def featurize_batch(self, b: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
            res = dict(b)
            res["fundamentals"] = torch.nan_to_num(b["fundamentals"], nan=0.0)
            res["macro"] = torch.nan_to_num(b["macro"], nan=0.0)
            return res

    b_nan_slot = {k: v.clone() for k, v in batch_clean.items()}
    b_nan_slot["fundamentals"][0, 4] = float("nan")
    b_feat = featurize_batch_preserving_slot_masks(_DummyImputingFeaturizer(), b_nan_slot)
    assert float(b_feat["fundamentals_obs_mask"][0, 4]) == 0.0

    handle.detach()


# ---------------------------------------------------------------------------
# 6. BF16 / FP32 / FP64 Parity & GB10/Blackwell CUDA Microbenchmark
# ---------------------------------------------------------------------------


def test_bf16_fp32_fp64_parity_and_cuda_microbenchmark() -> None:
    """Verify tight BF16/FP32/FP64 numerical parity and fast CUDA GB10 latency/VRAM check."""
    torch.manual_seed(101)
    n_assets, d = 64, 64
    cfg = MultimodalFrontierConfig.from_arm("MM3_full_cm_align_drop", hidden_dim=d)
    mod_64 = MultimodalFrontierModule(cfg).double().eval()
    mod_32 = copy.deepcopy(mod_64).float().eval()

    tok_64 = torch.randn(n_assets, 5, d, dtype=torch.float64)
    core_64 = torch.randn(n_assets, d, dtype=torch.float64)
    mask_64 = (torch.rand(n_assets, 5) > 0.3).double()
    mask_64[:, PRICE_IDX] = 1.0
    age_64 = (torch.rand(n_assets, 5, dtype=torch.float64) * 45.0) * mask_64

    with torch.no_grad():
        out_64, d_64 = mod_64(tok_64, mask_64, core_64, modality_age=age_64)
        out_32, d_32 = mod_32(
            tok_64.float(), mask_64.float(), core_64.float(), modality_age=age_64.float()
        )
        with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
            out_bf16, d_bf16 = mod_32(
                tok_64.bfloat16(),
                mask_64.bfloat16(),
                core_64.bfloat16(),
                modality_age=age_64.bfloat16(),
            )

    assert torch.isfinite(out_32).all() and torch.isfinite(out_bf16).all()
    assert torch.allclose(out_32.double(), out_64, atol=1e-4, rtol=1e-3)
    assert torch.allclose(out_bf16.double(), out_64, atol=3e-2, rtol=5e-2)
    assert torch.allclose(
        d_32["multimodal_confidence"].double(), d_64["multimodal_confidence"], atol=1e-4
    )
    assert torch.allclose(
        d_bf16["multimodal_confidence"].double(), d_64["multimodal_confidence"], atol=3e-2
    )

    if not torch.cuda.is_available():
        return

    # Fast CUDA microbenchmark (<5s, lean VRAM) on Blackwell GB10 / RTX PRO 6000
    dev = torch.device("cuda:0")
    cfg_gpu = MultimodalFrontierConfig.from_arm("MM3_full_cm_align_drop", hidden_dim=128)
    mm_gpu = MultimodalFrontierModule(cfg_gpu).to(dev)
    tok_g = torch.randn(512, 5, 128, device=dev, dtype=torch.bfloat16)
    core_g = torch.randn(512, 128, device=dev, dtype=torch.bfloat16)
    mask_g = (torch.rand(512, 5, device=dev) > 0.25).bfloat16()
    mask_g[:, PRICE_IDX] = 1.0
    age_g = (torch.rand(512, 5, device=dev, dtype=torch.bfloat16) * 45.0) * mask_g

    # BF16 vs FP32 parity on CUDA
    mm_gpu.eval()
    with torch.no_grad():
        o_fp32_g, _ = mm_gpu(
            tok_g.float(), mask_g.float(), core_g.float(), modality_age=age_g.float()
        )
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            o_bf16_g, _ = mm_gpu(tok_g, mask_g, core_g, modality_age=age_g)
    assert torch.isfinite(o_bf16_g).all()
    assert torch.allclose(o_bf16_g.float(), o_fp32_g, atol=3e-2, rtol=5e-2)

    # Latency & peak VRAM microbenchmark (train step with cm_align + eval inference)
    mm_gpu.train()
    torch.cuda.reset_peak_memory_stats(dev)
    for _ in range(3):
        mm_gpu.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            o_t, d_t = mm_gpu(tok_g, mask_g, core_g, modality_age=age_g)
            (o_t.float().pow(2).mean() + d_t["cm_align_loss"].float()).backward()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    iters = 10
    for _ in range(iters):
        mm_gpu.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            o_t, d_t = mm_gpu(tok_g, mask_g, core_g, modality_age=age_g)
            (o_t.float().pow(2).mean() + d_t["cm_align_loss"].float()).backward()
    torch.cuda.synchronize()
    train_ms = (time.perf_counter() - t0) * 1e3 / float(iters)
    peak_mb = torch.cuda.max_memory_allocated(dev) / 1e6
    assert math.isfinite(train_ms) and train_ms < 250.0, f"Too slow: {train_ms:.1f}ms"
    assert peak_mb < 1024.0, f"Excessive VRAM: {peak_mb:.1f}MB"

    # End-to-end CUDA BF16 check on attached Crown-Jewel 3-Mem v4 (M7)
    m7 = _build_any_family("mars_titan_3mem", "M7_mars_titan_v4_crown", hidden_dim=64).to(dev)
    attach_multimodal_frontier_to_model(m7, "mars_titan_3mem", arm="MM3_full_cm_align_drop")
    m7 = m7.to(dev)
    b_gpu = _make_synthetic_batch(n_assets=64, device=dev, dtype=torch.float32, seed=707)
    m7.train()
    with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
        o_m7 = m7(b_gpu, state=None)
    (o_m7["alpha"].float().pow(2).mean() + o_m7["cm_align_loss"].float()).backward()
    assert torch.isfinite(o_m7["alpha"]).all()
    assert torch.isfinite(o_m7["multimodal_confidence"]).all()


# ---------------------------------------------------------------------------
# 7. Global Blackwell Static Gates (`audit_zero_host_syncs == 0` & 0 runtime torch.tensor)
# ---------------------------------------------------------------------------


def test_static_zero_host_syncs_and_no_runtime_torch_tensor() -> None:
    """Verify `audit_zero_host_syncs == 0` and zero `torch.tensor(` calls outside `__init__`."""
    assert _SRC_PATH.is_file()
    audit = audit_zero_host_syncs(_SRC_PATH)
    assert audit["files_scanned"] == 1
    assert audit["forward_findings"] == 0, f"Forward host-syncs: {audit['findings']}"
    assert audit["total_findings"] == 0, f"Host-syncs found: {audit['findings']}"
    assert audit["clean"] is True
    assert audit["is_zero_host_sync_forward"] is True

    tree = ast.parse(_SRC_PATH.read_text(encoding="utf-8"), filename=str(_SRC_PATH))
    bad_calls: list[tuple[str, int]] = []

    class _TensorCallVisitor(ast.NodeVisitor):
        def __init__(self) -> None:
            self.fn_stack: list[str] = []

        def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
            self.fn_stack.append(node.name)
            self.generic_visit(node)
            self.fn_stack.pop()

        def visit_Call(self, node: ast.Call) -> None:
            if (
                isinstance(node.func, ast.Attribute)
                and node.func.attr == "tensor"
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "torch"
            ):
                cur = self.fn_stack[-1] if self.fn_stack else "<module>"
                if cur != "__init__":
                    bad_calls.append((cur, int(node.lineno)))
            self.generic_visit(node)

    _TensorCallVisitor().visit(tree)
    assert bad_calls == [], f"Found torch.tensor() outside __init__: {bad_calls}"


def test_zero_dead_parameters_and_eval_determinism_across_arms() -> None:
    """Every arm MM0..MM3 has 0 dead params in train() and bit-exact 0.0 repeatability in eval()."""
    torch.manual_seed(131)
    n_assets, d = 16, 32
    tok = torch.randn(n_assets, 5, d)
    core = torch.randn(n_assets, d)
    mask = torch.ones(n_assets, 5)
    mask[0::3, FUND_IDX] = 0.0
    mask[1::3, NEWS_IDX] = 0.0
    mask[2::4, CHART_IDX] = 0.0
    age = torch.rand(n_assets, 5) * 45.0 * mask

    for arm in MULTIMODAL_FRONTIER_ARMS:
        cfg = MultimodalFrontierConfig.from_arm(arm, hidden_dim=d)
        mod = MultimodalFrontierModule(cfg)

        # 1) Bit-exact eval() repeatability
        mod.eval()
        with _forbid_runtime_host_syncs(), torch.no_grad():
            y1, d1 = mod(tok, mask, core, modality_age=age)
            y2, d2 = mod(tok, mask, core, modality_age=age)
        assert float((y1 - y2).abs().max()) == 0.0, f"{arm}: non-deterministic eval fused output"
        assert float((d1["multimodal_confidence"] - d2["multimodal_confidence"]).abs().max()) == 0.0

        # 2) Zero dead parameters in train()
        mod.train()
        mod.zero_grad(set_to_none=True)
        gen = torch.Generator().manual_seed(77)
        with _forbid_runtime_host_syncs():
            yf, df = mod(tok, mask, core, modality_age=age, generator=gen)
            loss = yf.pow(2).mean() + df["cm_align_loss"]
            loss.backward()

        dead = [
            name
            for name, p in mod.named_parameters()
            if p.requires_grad
            and (
                p.grad is None
                or not torch.isfinite(p.grad).all()
                or float(p.grad.abs().max()) == 0.0
            )
        ]
        # Zero-init macro_film has live grads on weight/bias at step 0, while macro_norm.weight
        # receives non-zero grad starting at step 1 once macro_film.weight != 0!
        if dead:
            opt = torch.optim.SGD(mod.parameters(), lr=0.1)
            opt.step()
            mod.zero_grad(set_to_none=True)
            gen2 = torch.Generator().manual_seed(78)
            yf2, df2 = mod(tok, mask, core, modality_age=age, generator=gen2)
            (yf2.pow(2).mean() + df2["cm_align_loss"]).backward()
            dead_step1 = [
                name
                for name, p in mod.named_parameters()
                if p.requires_grad
                and (
                    p.grad is None
                    or not torch.isfinite(p.grad).all()
                    or float(p.grad.abs().max()) == 0.0
                )
            ]
            assert dead_step1 == [], f"{arm}: dead parameters remain after step 1: {dead_step1}"


def test_fp64_gradcheck_core_blocks() -> None:
    """Analytical vs finite-difference FP64 gradcheck on core differentiable blocks."""
    torch.manual_seed(141)
    n_assets, d = 4, 8
    mask = torch.ones(n_assets, 5, dtype=torch.float64)
    mask[0, NEWS_IDX] = 0.0
    mask[1, FUND_IDX] = 0.0
    age = (torch.rand(n_assets, 5, dtype=torch.float64) * 30.0 + 1.0) * mask

    # 1) ContinuousStalenessKernel gradcheck wrt age
    kern = ContinuousStalenessKernel(n_modalities=5, n_timescales=3).double()
    age_var = age.clone().requires_grad_(True)
    assert torch.autograd.gradcheck(
        lambda a: kern(a, mask)["freshness"],
        (age_var,),
        eps=1e-6,
        atol=1e-4,
        rtol=1e-3,
    )

    # 2) CrossModalContradictionAndConfirmationBlock gradcheck wrt mod_tokens
    inter = CrossModalContradictionAndConfirmationBlock(
        hidden_dim=d,
        interaction_dim=4,
        bilinear_rank=4,
        apply_macro_film=True,
    ).double()
    with torch.no_grad():
        assert inter.macro_film is not None
        inter.macro_film.weight.normal_(0.0, 0.1)
    tok_var = torch.randn(n_assets, 5, d, dtype=torch.float64, requires_grad=True)
    fused_var = torch.randn(n_assets, d, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(
        lambda t, f: inter(t, mask, fused_in=f)[0],
        (tok_var, fused_var),
        eps=1e-6,
        atol=1e-4,
        rtol=1e-3,
    )

    # 3) EvidentialPrecisionMultimodalFusion gradcheck wrt mod_tokens & core_emb
    fus = EvidentialPrecisionMultimodalFusion(
        hidden_dim=d,
        n_heads=2,
        n_timescales=3,
        interaction_dim=4,
        bilinear_rank=4,
        use_staleness_kernel=True,
        use_evidential_precision=True,
        use_macro_film=True,
        use_cross_modal_interactions=True,
    ).double()
    tok2 = torch.randn(n_assets, 5, d, dtype=torch.float64, requires_grad=True)
    core2 = torch.randn(n_assets, d, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(
        lambda t, c: fus(t, mask, c, modality_age=age)[0],
        (tok2, core2),
        eps=1e-6,
        atol=1e-4,
        rtol=1e-3,
    )


@pytest.mark.parametrize(
    "tag,family,variant",
    [
        ("F2", "holographic_brain", "nb_v2_fhrr_lgn_pi"),
        ("F3", "mmarrs_titan", "v14c_tied_xasset_cf"),
    ],
)
def test_f2_f3_zero_aux_leak_core_anchor_hdrop_aligner_and_live_holo3l(
    tag: str, family: str, variant: str
) -> None:
    """Regression #418 P0-1/P0-3: zero aux leak in core_anchor/aligner/h_drop + live 3L."""
    torch.manual_seed(151)
    model = _build_any_family(family, variant, hidden_dim=32)
    handle = attach_multimodal_frontier_to_model(model, family, arm="MM3_full_cm_align_drop")

    if family == "holographic_brain":
        assert isinstance(model.fusion_norm, nn.Identity), "F2 outer fusion_norm must be Identity"
    if family == "mmarrs_titan":
        assert model.ssl_alignment is None, "F3 legacy ssl_alignment must be bypassed"

    captured: dict[str, torch.Tensor] = {}

    def _cap_frontier(_m: nn.Module, args: tuple[object, ...], kwargs: dict[str, object]) -> None:
        captured["mod_tokens"] = args[0].detach().clone()  # type: ignore[union-attr]
        captured["core_emb"] = args[2].detach().clone()  # type: ignore[union-attr]
        at = kwargs.get("align_mod_tokens")
        assert isinstance(at, torch.Tensor), f"{tag}: align_mod_tokens must be passed"
        captured["align_tok"] = at.detach().clone()

    h_cap = handle.frontier_module.register_forward_pre_hook(_cap_frontier, with_kwargs=True)

    b_base = _make_synthetic_batch(n_assets=16, seed=161)
    # Perturb ONLY slow view (fundamentals + news) -> fast view & core_anchor stay 0.0 diff!
    b_slow = {k: v.clone() for k, v in b_base.items()}
    b_slow["fundamentals"] = b_slow["fundamentals"] + 10.0
    b_slow["news"] = b_slow["news"] - 10.0
    # Perturb ALL 4 aux modalities (prices + physics fixed) -> core_anchor & 100%-drop h_drop 0!
    b_aux = {k: v.clone() for k, v in b_base.items()}
    for k in ("fundamentals", "macro", "news", "charts"):
        b_aux[k] = b_aux[k] + 10.0

    model.eval()
    with torch.no_grad():
        _ = model(b_base, state=None)
        c_base = captured["core_emb"].clone()
        a_base = captured["align_tok"].clone()

        _ = model(b_slow, state=None)
        c_slow = captured["core_emb"].clone()
        a_slow = captured["align_tok"].clone()

        _ = model(b_aux, state=None)
        c_aux = captured["core_emb"].clone()
        a_aux = captured["align_tok"].clone()
    h_cap.remove()

    # 1) Exact 0.0 aux leakage into `core_anchor`
    assert float((c_aux - c_base).abs().max()) == 0.0, f"{tag}: aux leaked into core_anchor!"
    assert float((c_slow - c_base).abs().max()) == 0.0, f"{tag}: slow view leaked into core_anchor!"

    # 2) Exact 0.0 contrastive shortcut leak: slow perturbation cannot touch pre-3L fast view!
    assert float((a_slow[:, PRICE_IDX] - a_base[:, PRICE_IDX]).abs().max()) == 0.0
    assert float((a_slow[:, CHART_IDX] - a_base[:, CHART_IDX]).abs().max()) == 0.0

    # 3) Exact 0.0 dropped-aux leak into `h_drop` when all aux modalities are dropped!
    drop_mask_all = b_base["modality_mask"].clone()
    drop_mask_all[:, 1:] = 0.0
    with torch.no_grad():
        hd_base, _ = handle.frontier_module.fusion(a_base, drop_mask_all, c_base)
        hd_aux, _ = handle.frontier_module.fusion(a_aux, drop_mask_all, c_aux)
    assert float((hd_aux - hd_base).abs().max()) == 0.0, f"{tag}: dropped aux leaked into h_drop!"

    # 4) Verify `holographic_3l` remains 100% live with non-zero gradients during training!
    model.train()
    model.zero_grad(set_to_none=True)
    out_tr = model(b_base, state=None)
    if family == "mmarrs_titan":
        assert out_tr.get("ssl_loss") is None, "F3 legacy ssl_loss must not confound MM0..MM3!"
    (out_tr["alpha"].pow(2).mean() + out_tr["cm_align_loss"]).backward()
    holo = getattr(model, "holographic_3l", None)
    assert holo is not None
    live_holo = sum(
        1
        for p in holo.parameters()
        if p.grad is not None and torch.isfinite(p.grad).all() and float(p.grad.abs().max()) > 0.0
    )
    assert live_holo > 0, f"{tag}: holographic_3l received 0 live gradients!"

    handle.detach()
    if family == "holographic_brain":
        assert not isinstance(model.fusion_norm, nn.Identity)
    if family == "mmarrs_titan":
        assert model.ssl_alignment is not None
        assert all(p.requires_grad for p in model.ssl_alignment.parameters())


def test_3mem_zero_unfrozen_bypassed_params_and_smooth_macro_scale() -> None:
    """Regression for #418 P0-2 (`set_modality_fusion`) & P1-1 (real US_2015 `macro[:, 5]>8`)."""
    torch.manual_seed(171)
    for variant in ("M5_mars_titan_v3_unified", "M7_mars_titan_v4_crown"):
        m3 = _build_any_family("mars_titan_3mem", variant, hidden_dim=32)
        assert getattr(m3, "set_modality_fusion", None) is not None
        assert all(p.requires_grad for p in m3.set_modality_fusion.parameters())

        handle = attach_multimodal_frontier_to_model(
            m3, "mars_titan_3mem", arm="MM3_full_cm_align_drop"
        )
        # All bypassed `set_modality_fusion` params MUST be frozen while attached!
        unfrozen_legacy = [
            n for n, p in m3.set_modality_fusion.named_parameters() if p.requires_grad
        ]
        assert unfrozen_legacy == [], f"{variant}: unfrozen set_modality_fusion: {unfrozen_legacy}"

        handle.detach()
        assert all(p.requires_grad for p in m3.set_modality_fusion.parameters())

    # Real US_2015 macro[:, 5] ranges [13.67, 14.85] -> smooth asinh must preserve variance & grads!
    enc = ContinuousStalenessModalityEncoder(
        prices_dim=16, fundamentals_dim=19, macro_dim=12, news_dim=9, charts_dim=14, hidden_dim=32
    )
    b = _make_synthetic_batch(n_assets=16, seed=181)
    macro_hi = torch.zeros_like(b["macro"])
    macro_hi[:, 5] = torch.linspace(13.67, 14.85, 16)
    macro_hi.requires_grad_(True)
    b_hi = dict(b, macro=macro_hi)
    b_hi["macro_obs_mask"] = torch.ones_like(macro_hi)
    toks, _, _ = enc(b_hi)
    macro_tok = toks[:, MACRO_IDX, :]
    assert float(macro_tok.detach().std(dim=0).mean()) > 1e-4, "High-scale macro signal flattened!"
    # Use a directional readout (RMSNorm has constant L2 norm -> pow(2).sum() has ~0 grad!)
    dir_w = torch.linspace(-1.0, 1.0, macro_tok.shape[-1], dtype=macro_tok.dtype)
    (macro_tok * dir_w).sum().backward()
    assert macro_hi.grad is not None and float(macro_hi.grad[:, 5].abs().max()) > 1e-4


def test_aligner_large_n_off_stride_dual_observed_and_muon_embed_routing() -> None:
    """Regression for #419 P1-3 (N=2724 off-stride dual coverage) & P2-1 (Muon embed routing)."""
    torch.manual_seed(191)
    n_big, d = 2724, 32
    aligner = CausalCrossModalContrastiveAligner(hidden_dim=d, max_nce_assets=512).train()
    tok = torch.randn(n_big, 5, d)
    mask = torch.zeros(n_big, 5)
    mask[:, PRICE_IDX] = 1.0
    # Place ALL 200 dual-observed assets exclusively at off-stride indices `1, 6, 11, ...`!
    off_stride_idx = torch.arange(1, 1 + 200 * 5, 5)
    mask[off_stride_idx, NEWS_IDX] = 1.0

    with _forbid_runtime_host_syncs():
        out = aligner(tok, mask, compute_loss=True, generator=torch.Generator().manual_seed(7))
    assert float(out["loss_infonce"].detach()) > 0.0, "Off-stride dual assets were starved!"
    assert float(out["loss_barlow"].detach()) > 0.0
    assert float(out["total"].detach()) > 0.0

    # Verify cross-run randomized index coverage when >512 dual-observed assets exist
    mask_all_dual = torch.ones(n_big, 5)
    tok_leaf = torch.randn(n_big, 5, d, requires_grad=True)
    o1 = aligner(
        tok_leaf, mask_all_dual, compute_loss=True, generator=torch.Generator().manual_seed(1)
    )
    o1["total"].backward()
    nz1 = (tok_leaf.grad.abs().sum(dim=(1, 2)) > 0).nonzero().squeeze(-1)
    tok_leaf.grad = None
    o2 = aligner(
        tok_leaf, mask_all_dual, compute_loss=True, generator=torch.Generator().manual_seed(2)
    )
    o2["total"].backward()
    nz2 = (tok_leaf.grad.abs().sum(dim=(1, 2)) > 0).nonzero().squeeze(-1)
    union_cnt = len(set(nz1.tolist()) | set(nz2.tolist()))
    assert union_cnt > 800, f"Expected unbiased cross-run coverage > 800, got {union_cnt}"

    # Verify #419 P2-1: u_miss_embed/u_pres_embed/mod_type_embed routed to AdamW (use_muon=False)
    m7 = _build_any_family("mars_titan_3mem", "M7_mars_titan_v4_crown", hidden_dim=32)
    handle = attach_multimodal_frontier_to_model(
        m7, "mars_titan_3mem", arm="MM3_full_cm_align_drop"
    )
    opt_muon = ScheduleFreeMuonOptimizer(m7, lr=1e-3, weight_decay=1e-2)
    embed_ids = {
        id(handle.frontier_module.fusion.u_miss_embed),
        id(handle.frontier_module.fusion.u_pres_embed),
        id(handle.frontier_module.fusion.mod_type_embed),
    }
    for grp in opt_muon.param_groups:
        if grp.get("use_muon", False):
            for p in grp["params"]:
                assert id(p) not in embed_ids, "Learned token embed routed to Muon Newton-Schulz!"
    handle.detach()

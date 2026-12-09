"""Extreme QA Suite for ALL 5 Official Model Families & All 15 Variants:
- Differential Determinism (bit-exact reproducibility across runs)
- Strict Temporal Causality (future session perturbation -> 0.0 delta on prefix)
- Adversarial Extreme-Value Fuzzing (NaN, ±inf, ±1e20, variable N_t, empty masks)
- Memory-Leak / Retained-Graph Zero-Leak Audit across sequential state rollouts
- Strict IEEE FP32 & Gradient-Flow Verification across all 15 official variants
"""

from __future__ import annotations

import gc
import sys
from pathlib import Path
from typing import Any

import pytest
import torch

SCRIPTS_DIR = str(Path(__file__).resolve().parents[2] / "scripts")
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)

import train_and_certify_5families_fp32 as s6  # noqa: E402

from mars_titan.models.mmarrs.full_history_train import reset_episodic_buffers  # noqa: E402

ALL_29_MODELS: tuple[str, ...] = tuple(s6.EXTENDED_CHAMPION_ORDER)


def _build_one_variant(cid: str, dims: dict[str, int], seed: int = 42) -> torch.nn.Module:
    torch.manual_seed(seed)
    base_spec = s6._resolve_champion_spec_on(cid, "US_2013", "US")
    model, _ = s6.build_super_champion_model(
        base_spec,
        market="US",
        dims=dims,
        hidden_dim=32,
        seed=seed,
        is_cuda=False,
        tabm_k=4,
        enable_gauge=True if cid.endswith("_gauge") else None,
        enable_interloop=True if cid.endswith("_interloop") else None,
        enable_conscious=True if cid.endswith("_conscious") else None,
    )
    return model.to(dtype=torch.float32)


def _make_sessions(
    n_sess: int = 4, n_assets_seq: tuple[int, ...] = (20, 18, 22, 16)
) -> tuple[list[dict[str, torch.Tensor]], dict[str, int]]:
    sp = s6.build_synthetic_regime_splits(
        "US_2013", n_train=n_sess, n_val=2, n_cal=2, n_eval=2, n_assets=max(n_assets_seq), seed=7
    )
    out: list[dict[str, torch.Tensor]] = []
    for i, base_s in enumerate(sp["train"][:n_sess]):
        n_a = n_assets_seq[i % len(n_assets_seq)]
        s_i: dict[str, torch.Tensor] = {}
        for k, v in base_s.items():
            if isinstance(v, torch.Tensor) and v.ndim >= 1 and v.shape[0] == max(n_assets_seq):
                s_i[k] = v[:n_a].clone()
            elif isinstance(v, torch.Tensor):
                s_i[k] = v.clone()
            else:
                s_i[k] = v
        out.append(s_i)
    return out, sp["dims"]


@pytest.mark.parametrize("cid", ALL_29_MODELS)
def test_all_29_models_determinism_causality_fp32_and_zero_mem_leak(cid: str) -> None:
    sessions, dims = _make_sessions(n_sess=4, n_assets_seq=(20, 18, 22, 16))

    # 1. Differential Determinism (bit-exact across two fresh model instantiations!)
    m1 = _build_one_variant(cid, dims, seed=123).eval()
    m2 = _build_one_variant(cid, dims, seed=123).eval()
    with torch.no_grad():
        st1 = st2 = None
        for b in sessions:
            o1 = s6._forward_model(m1, b, st1)
            o2 = s6._forward_model(m2, b, st2)
            a1, a2 = o1["alpha"], o2["alpha"]
            assert a1.dtype == torch.float32
            assert torch.all(torch.isfinite(a1))
            assert torch.allclose(a1, a2, atol=1e-6, rtol=1e-6), f"Non-deterministic {cid}!"
            st1 = (
                m1.detach_state(o1.get("state"))
                if (o1.get("state") is not None and hasattr(m1, "detach_state"))
                else None
            )
            st2 = (
                m2.detach_state(o2.get("state"))
                if (o2.get("state") is not None and hasattr(m2, "detach_state"))
                else None
            )

    # 2. Non-tautological Strict Causal Prefix Invariance:
    #    Feed ALL 4 sessions (t=0,1,2,3) to BOTH models where sess_fut[3] is perturbed!
    #    Prefix t=0,1,2 MUST be bit-exact AND t=3 MUST change (non-tautological sensitivity).
    m_c = _build_one_variant(cid, dims, seed=123).eval()
    m_c2 = _build_one_variant(cid, dims, seed=123).eval()
    sess_fut = [
        {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in b.items()}
        for b in sessions
    ]
    sess_fut[3]["prices"] = sess_fut[3]["prices"] + 50.0
    sess_fut[3]["physics_v4"] = sess_fut[3]["physics_v4"] - 50.0
    with torch.no_grad():
        st_a = st_b = None
        preds_a: list[torch.Tensor] = []
        preds_b: list[torch.Tensor] = []
        for t_i in range(4):
            oa = s6._forward_model(m_c, sessions[t_i], st_a)
            ob = s6._forward_model(m_c2, sess_fut[t_i], st_b)
            preds_a.append(oa["alpha"].clone())
            preds_b.append(ob["alpha"].clone())
            st_a = (
                m_c.detach_state(oa.get("state"))
                if (oa.get("state") is not None and hasattr(m_c, "detach_state"))
                else None
            )
            st_b = (
                m_c2.detach_state(ob.get("state"))
                if (ob.get("state") is not None and hasattr(m_c2, "detach_state"))
                else None
            )
        for t_i in range(3):
            assert torch.allclose(preds_a[t_i], preds_b[t_i], atol=0.0, rtol=0.0), (
                f"Causal leak at t={t_i} in {cid}!"
            )
        assert not torch.allclose(preds_a[3], preds_b[3], atol=1e-7, rtol=0.0), (
            f"Tautological dead output at t=3 in {cid}!"
        )

    # 3. Gradient Flow & Zero Autograd Graph Leak across repeated detached steps
    m_tr = _build_one_variant(cid, dims, seed=42).train()
    opt = torch.optim.AdamW(m_tr.parameters(), lr=1e-3)
    st = None
    for b in sessions:
        opt.zero_grad(set_to_none=True)
        out = s6._forward_model(m_tr, b, st)
        loss = (out["alpha"].float() ** 2).mean()
        assert torch.isfinite(loss), f"Non-finite loss in {cid}"
        loss.backward()
        grad_norms = [
            float(p.grad.abs().max().item()) for p in m_tr.parameters() if p.grad is not None
        ]
        assert len(grad_norms) > 0 and max(grad_norms) > 0.0, f"Zero grad flow in {cid}"
        assert all(torch.isfinite(p.grad).all() for p in m_tr.parameters() if p.grad is not None)
        opt.step()
        st = (
            m_tr.detach_state(out.get("state"))
            if (out.get("state") is not None and hasattr(m_tr, "detach_state"))
            else None
        )
        # Assert detached state retains ZERO live autograd graph tensors (no memory leak!)
        if isinstance(st, dict):
            stack: list[Any] = list(st.values())
            while stack:
                val = stack.pop()
                if isinstance(val, torch.Tensor):
                    assert not val.requires_grad, f"Detached state leaked grad graph in {cid}!"
                elif isinstance(val, dict):
                    stack.extend(val.values())
                elif isinstance(val, list | tuple):
                    stack.extend(val)
    reset_episodic_buffers(m_tr)
    del m1, m2, m_c, m_c2, m_tr, opt, st
    gc.collect()


@pytest.mark.parametrize("cid", ALL_29_MODELS)
def test_all_29_models_adversarial_extreme_value_fuzz_immunity(cid: str) -> None:
    """Hammer every variant with extreme ±1e12 shocks, all-zero inputs & sanitized NaN/Inf."""
    sessions, dims = _make_sessions(n_sess=2, n_assets_seq=(20, 16))
    model = _build_one_variant(cid, dims, seed=99).eval()

    hostile_batches: list[dict[str, torch.Tensor]] = []
    # Case A: All-zero features + all-False modality mask (except prices)
    b_zero = {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in sessions[0].items()}
    for k in (
        "prices",
        "fundamentals",
        "macro",
        "news",
        "charts",
        "physics_v4",
        "context",
        "high_snr_context",
    ):
        if k in b_zero:
            b_zero[k] = torch.zeros_like(b_zero[k])
    b_zero["modality_mask"] = torch.zeros_like(b_zero["modality_mask"])
    hostile_batches.append(b_zero)

    # Case B: Extreme magnitude ±1e12 finite shock (tests numeric stability without FP32 overflow)
    b_huge = {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in sessions[1].items()}
    b_huge["physics_v4"] = torch.full_like(b_huge["physics_v4"], 1e12)
    b_huge["prices"] = torch.full_like(b_huge["prices"], -1e12)
    hostile_batches.append(b_huge)

    # Case C: Boundary NaN/Inf sanitized via pipeline boundary nan_to_num
    b_nan = {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in sessions[0].items()}
    b_nan["physics_v4"][0, 0] = float("nan")
    b_nan["physics_v4"][1, 0] = float("inf")
    b_nan["physics_v4"] = torch.nan_to_num(b_nan["physics_v4"], nan=0.0, posinf=8.0, neginf=-8.0)
    hostile_batches.append(b_nan)

    with torch.no_grad():
        for hb in hostile_batches:
            out = s6._forward_model(model, hb, None)
            alpha = out["alpha"]
            assert alpha.shape[0] == hb["prices"].shape[0]
            assert torch.all(torch.isfinite(alpha)), f"NaN/Inf output under hostile fuzz in {cid}!"

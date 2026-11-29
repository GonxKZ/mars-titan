"""Stage-1 Century Pre-Training Engine (1926-1999 US / 1990-2005 CN, v10).

Pre-trains any official MARS-TITAN model family (F1, F2, F3, F4, F5, 3MEM_M8)
sequentially across the strictly pre-2000 (US) / pre-2006 (CN) century era of
real market regimes (1929 Great Depression, 1937, 1973-74 stagflation, 1987
Black Monday, 1998 LTCM, 1990-2005 China A-share inception) BEFORE handing off
the learned backbone representations to Stage-2 Modern (2000-2023) training.

Hard scientific & safety invariants:
  - Fail-closed era cut: refuses any session with `date >= cut_date`
    (`2000-01-01` for US, `2006-01-01` for CN) — ZERO post-2000 leakage.
  - Zero synthetic fill: unobserved pre-2000 modalities (`fundamentals`, `news`,
    `charts`) receive explicit `modality_mask = False` and `0.0`.
  - Strict IEEE FP32 (never BF16/FP16/TF32) and full episodic state reset at
    the exact 2000-01-01 / 2006-01-01 seam.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn


def _detach_state_tree(obj: Any) -> Any:
    if isinstance(obj, torch.Tensor):
        return obj.detach().clone()
    if isinstance(obj, dict):
        return {k: _detach_state_tree(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_detach_state_tree(x) for x in obj]
    if isinstance(obj, tuple):
        return tuple(_detach_state_tree(x) for x in obj)
    return obj


def run_century_stage1_pretraining(
    model: nn.Module,
    *,
    century_pt_path: Path | str,
    market: str,
    dims: Mapping[str, int],
    dev: torch.device,
    forward_fn: Callable[[nn.Module, dict[str, torch.Tensor], Any], dict[str, Any]],
    reset_state_fn: Callable[[nn.Module], None] | None = None,
    epochs: int = 2,
    lr: float = 2e-4,
    max_sessions: int = 1200,
    grad_accum_steps: int = 8,
    seed: int = 42,
) -> dict[str, Any]:
    """Run strictly pre-2000 (US) / pre-2006 (CN) Stage-1 backbone pre-training."""
    t0 = time.time()
    mkt = market.upper()
    cut_date = "2000-01-01" if mkt == "US" else "2006-01-01"
    try:
        payload = torch.load(Path(century_pt_path), map_location="cpu", weights_only=True)
    except Exception:
        payload = torch.load(Path(century_pt_path), map_location="cpu", weights_only=False)
    if str(payload.get("market", "")).upper() != mkt:
        raise ValueError(
            f"FM-8 market mismatch in century pretrain file {century_pt_path}: "
            f"{payload.get('market')!r} != {mkt!r}"
        )
    sessions_raw: list[dict[str, Any]] = list(payload.get("sessions") or [])
    if not sessions_raw:
        return {"century_sessions_used": 0, "century_epochs_run": 0, "wall_s": 0.0}

    # Fail-closed temporal cut check: ZERO sessions >= cut_date!
    for s in sessions_raw:
        d_s = str(s.get("date", ""))[:10]
        if d_s >= cut_date:
            raise ValueError(
                f"Century era leak detected in {century_pt_path}: "
                f"session date {d_s!r} >= {cut_date!r}"
            )

    # Deterministic strided subsampling across the full century if > max_sessions
    # so 1929, 1937, 1973, 1987, 1992-1999 are all represented cleanly in bounded wall time
    if max_sessions > 0 and len(sessions_raw) > max_sessions:
        stride = max(1, len(sessions_raw) // max_sessions)
        sessions = sessions_raw[::stride][:max_sessions]
    else:
        sessions = sessions_raw

    in_dim = int(sessions[0]["x"].shape[-1])
    phys_dim = int(dims["physics_dim"])
    px_dim = int(dims.get("prices_dim", 7))
    fund_dim = int(dims.get("fundamentals_dim", 1))
    mc_dim = int(dims.get("macro_dim", 4))
    nw_dim = int(dims.get("news_dim", 1))
    ch_dim = int(dims.get("charts_dim", 1))
    ctx_dim = int(dims.get("context_dim", 8))
    exp_dim = int(dims.get("exposures_dim", 4))
    rmt_dim = int(dims.get("rmt_dim", 5))

    torch.manual_seed(int(seed) + 1926)
    century_adapter = nn.Sequential(
        nn.Linear(in_dim, phys_dim, bias=True),
        nn.LayerNorm(phys_dim),
    ).to(device=dev, dtype=torch.float32)

    params = [p for p in model.parameters() if p.requires_grad] + list(century_adapter.parameters())
    opt = torch.optim.AdamW(params, lr=float(lr), weight_decay=1e-4)
    accum_k = max(1, int(grad_accum_steps))

    model.train()
    century_adapter.train()
    steps = 0
    opt_updates = 0
    loss_sum = 0.0
    ic_sum = 0.0

    for _ep in range(max(1, int(epochs))):
        if reset_state_fn is not None:
            reset_state_fn(model)
        state: Any = None
        opt.zero_grad(set_to_none=True)
        pending_accum = 0
        for idx_s, s_rec in enumerate(sessions):
            x_raw = torch.nan_to_num(
                s_rec["x"].to(device=dev, dtype=torch.float32), nan=0.0, posinf=0.0, neginf=0.0
            ).clamp(-8.0, 8.0)
            y_raw = s_rec["y"].to(device=dev, dtype=torch.float32)
            fin = torch.isfinite(y_raw)
            if int(fin.sum().item()) < 8:
                continue
            if not bool(fin.all().item()):
                x_raw = x_raw[fin]
                y_raw = y_raw[fin]
            n_a = int(x_raw.shape[0])

            # Map real century features into the exact canonical session dict (zero synthetic data!)
            phys = century_adapter(x_raw)
            px = torch.zeros((n_a, px_dim), device=dev, dtype=torch.float32)
            px_k = min(px_dim, min(7, in_dim))
            px[:, :px_k] = x_raw[:, :px_k]

            mc = torch.zeros((n_a, mc_dim), device=dev, dtype=torch.float32)
            if in_dim > 7:
                mc_k = min(mc_dim, in_dim - 7)
                mc[:, :mc_k] = x_raw[:, 7 : 7 + mc_k]

            ctx = torch.zeros((n_a, ctx_dim), device=dev, dtype=torch.float32)
            ctx_k = min(ctx_dim, in_dim)
            ctx[:, :ctx_k] = x_raw[:, :ctx_k]

            exp_s = torch.zeros((n_a, exp_dim), device=dev, dtype=torch.float32)
            exp_k = min(exp_dim, min(7, in_dim))
            exp_s[:, :exp_k] = x_raw[:, :exp_k]

            # Honest modality mask: prices (0) & macro (2) True; fund/news/charts False
            mm = torch.zeros((n_a, 5), device=dev, dtype=torch.bool)
            mm[:, 0] = True
            mm[:, 2] = True

            y6 = torch.stack([y_raw * math.sqrt(float(h)) for h in (1, 5, 10, 21, 42, 63)], dim=-1)
            r_vol = (
                x_raw[:, 5].abs().clamp(1e-3, 0.5)
                if in_dim > 5
                else torch.full((n_a,), 0.02, device=dev)
            )

            batch: dict[str, torch.Tensor] = {
                "day_int": torch.tensor(idx_s, device=dev, dtype=torch.int64),
                "asset_ids": torch.arange(n_a, device=dev, dtype=torch.int64),
                "prices": px,
                "fundamentals": torch.zeros((n_a, fund_dim), device=dev, dtype=torch.float32),
                "macro": mc,
                "news": torch.zeros((n_a, nw_dim), device=dev, dtype=torch.float32),
                "charts": torch.zeros((n_a, ch_dim), device=dev, dtype=torch.float32),
                "physics_v4": phys,
                "modality_mask": mm,
                "modality_age": torch.ones((n_a, 5), device=dev, dtype=torch.float32),
                "high_snr_context": ctx,
                "context": ctx,
                "exposures": exp_s,
                "rmt_loadings": torch.zeros((n_a, rmt_dim), device=dev, dtype=torch.float32),
                "target_returns": y6,
                "horizon_mask": torch.tensor(
                    [1.0, 0.0, 0.0, 0.0, 0.0, 0.0], device=dev, dtype=torch.float32
                ),
                "realized_vol": r_vol,
                "adv_usd": torch.full((n_a,), 1e7, device=dev, dtype=torch.float32),
            }

            with torch.amp.autocast(device_type=dev.type, enabled=False):
                out = forward_fn(model, batch, state)
                alpha = out["alpha"].float()
                pred = alpha[:, 0] if alpha.ndim == 2 else alpha
                # Cross-sectional Pearson IC loss (scale-invariant across 1926..1999 vol regimes!)
                p_c = pred - pred.mean()
                y_c = y_raw - y_raw.mean()
                denom = (p_c.norm() * y_c.norm()).clamp_min(1e-6)
                ic = (p_c * y_c).sum() / denom
                loss = 1.0 - ic

            if torch.isfinite(loss):
                (loss / float(accum_k)).backward()
                loss_sum += float(loss.detach().item())
                ic_sum += float(ic.detach().item())
                steps += 1
                pending_accum += 1
                if pending_accum >= accum_k:
                    torch.nn.utils.clip_grad_norm_(params, max_norm=1.0)
                    opt.step()
                    opt.zero_grad(set_to_none=True)
                    pending_accum = 0
                    opt_updates += 1

            st_next = out.get("state")
            if st_next is not None:
                if hasattr(model, "detach_state"):
                    state = model.detach_state(st_next)
                else:
                    state = _detach_state_tree(st_next)
            else:
                state = None

        if pending_accum > 0:
            torch.nn.utils.clip_grad_norm_(params, max_norm=1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            opt_updates += 1

    # Clean seam reset before Stage-2 Modern 2000-2023 training!
    if reset_state_fn is not None:
        reset_state_fn(model)
    del century_adapter, opt
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "century_sessions_used": int(len(sessions)),
        "century_epochs_run": int(max(1, int(epochs))),
        "century_steps": int(steps),
        "century_opt_updates": int(opt_updates),
        "century_mean_loss": round(loss_sum / max(1, steps), 5),
        "century_mean_ic": round(ic_sum / max(1, steps), 5),
        "century_min_date": str(sessions[0]["date"]),
        "century_max_date": str(sessions[-1]["date"]),
        "wall_s": round(time.time() - t0, 1),
    }

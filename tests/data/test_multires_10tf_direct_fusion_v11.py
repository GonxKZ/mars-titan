"""Strict CPU verification suite for All-10-Timeframe Ultra-Granular Direct Fusion (Wave-11).

Covers:
  1. Static zero host-sync & zero runtime ``torch.tensor(...)`` AST checks.
  2. Real ISO-week ``build_weekly_1w_parquets_pre2024`` builder proving ``0`` post-2023 rows.
  3. Exact ``10/10`` timeframes + ``16`` institutional microstructure estimators (Amihud,
     Corwin-Schultz/Roll spread, Parkinson/GK/RS/Yang-Zhang vol, signed BNS jump-vs-bipower,
     VPIN toxicity, Lo-MacKinlay VR/Hurst, downside semi-variance, trailing drawdown) +
     sequential intra-session trajectory slices (``13`` US / ``8`` CN), strict
     ``bar_end_date <= session_date`` anti-lookahead (``0.00e+00`` diff on unfinished bar
     mutations), and ``0%`` synthetic fill on missing pre-1992 intraday scales.
  4. ``MultiScale10TFFusionAdapter`` fusing ``[N, 10, 16]`` + ``[N, 13/8, 6]`` trajectory +
     ``[N, 14]`` QuantMind news/factor features: ``0`` syncs to ``N=6,000``, ``0`` Dynamo
     breaks, exact ``FP64`` ``gradcheck``, 100% live step-0 grads, jump-noise attenuation,
     and ``N=0/1/NaN/Inf/1e20`` + ``100%`` missingness safety.
"""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from mars_titan.data.multires_10tf_direct_fusion_v11 import (
    FEATURES_PER_TF_10,
    INTRADAY_TIMEFRAMES,
    TIMEFRAMES_10,
    TRAJ_FEATURES_6,
    Causal10TimeframeTensorBuilder,
    MultiScale10TFConfig,
    MultiScale10TFFusionAdapter,
    build_weekly_1w_parquets_pre2024,
)
from mars_titan.models.mmarrs.blackwell_kernels import audit_zero_host_syncs
from mars_titan.models.mmarrs.dl_holistic_frontier_guards import ZeroSyncAndCuSolverDispatchGuard

REPO_ROOT = Path(__file__).resolve().parents[2]
MOD_SRC = REPO_ROOT / "src" / "mars_titan" / "data" / "multires_10tf_direct_fusion_v11.py"


def test_static_zero_sync_and_zero_runtime_torch_tensor() -> None:
    """Static audit: 0 host-sync patterns and 0 runtime torch.tensor(...) calls."""
    rep = audit_zero_host_syncs(MOD_SRC)
    assert rep["clean"] and rep["total_findings"] == 0, f"Host-sync findings: {rep}"

    tree = ast.parse(MOD_SRC.read_text(encoding="utf-8"))
    bad: list[int] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if (
                isinstance(node.func.value, ast.Name)
                and node.func.value.id == "torch"
                and node.func.attr == "tensor"
            ):
                bad.append(int(node.lineno))
    assert bad == [], f"Runtime torch.tensor(...) calls at lines: {bad}"


def test_build_weekly_1w_parquets_pre2024_seals_post2023_and_aggregates_iso_weeks(
    tmp_path: Path,
) -> None:
    """Real 1w builder aggregates ISO weeks accurately and strictly excludes >=2024-01-01."""
    d1_dir = tmp_path / "US" / "precios_multiresolucion" / "1d"
    d1_dir.mkdir(parents=True)
    rows_2023 = [
        dict(
            ticker="AAPL",
            session_date="2023-12-18",
            open=196.0,
            high=197.0,
            low=194.0,
            close=195.0,
            volume=1000.0,
            has_intraday=True,
            rv_5m=0.012,
        ),
        dict(
            ticker="AAPL",
            session_date="2023-12-22",
            open=195.0,
            high=199.0,
            low=193.0,
            close=198.0,
            volume=1500.0,
            has_intraday=True,
            rv_5m=0.014,
        ),
        dict(
            ticker="AAPL",
            session_date="2023-12-29",
            open=193.0,
            high=194.5,
            low=191.5,
            close=192.5,
            volume=1200.0,
            has_intraday=False,
            rv_5m=None,
        ),
        # Poison 2024 row inside 2023 file must be strictly excluded!
        dict(
            ticker="AAPL",
            session_date="2024-01-02",
            open=187.0,
            high=188.0,
            low=183.0,
            close=185.0,
            volume=2000.0,
            has_intraday=False,
            rv_5m=None,
        ),
    ]
    pq.write_table(pa.Table.from_pylist(rows_2023), str(d1_dir / "2023.parquet"))

    rep = build_weekly_1w_parquets_pre2024(tmp_path, markets=("US",))
    us_meta = rep["markets"]["US"]
    assert us_meta["n_rows"] == 2
    assert us_meta["post_2023_rows"] == 0
    assert us_meta["max_date"] == "2023-12-29"

    out_tbl = pq.read_table(str(tmp_path / us_meta["relpath"])).to_pylist()
    w51 = out_tbl[0]
    assert w51["iso_year_week"] == "2023-W51"
    assert w51["first_date"] == "2023-12-18"
    assert w51["last_date"] == "2023-12-22"
    assert w51["bar_end_date"] == "2023-12-22"
    assert w51["open"] == pytest.approx(196.0)
    assert w51["high"] == pytest.approx(199.0)
    assert w51["low"] == pytest.approx(193.0)
    assert w51["close"] == pytest.approx(198.0)
    assert w51["volume"] == pytest.approx(2500.0)
    assert w51["n_trading_days"] == 2
    assert w51["is_post_2023_extension"] is False


def test_strict_10tf_microstructure_trajectory_anti_lookahead_and_pre1992_zero_fill() -> None:
    """Verify 10/10 TFs, 16 microstructure channels, 13/8 trajectories, causality & 0% synthetic."""
    assert len(TIMEFRAMES_10) == 10
    assert len(FEATURES_PER_TF_10) == 16
    assert len(TRAJ_FEATURES_6) == 6
    builder_us = Causal10TimeframeTensorBuilder(strict_pre_2024=True, market="US")
    builder_cn = Causal10TimeframeTensorBuilder(strict_pre_2024=True, market="CN")
    assert builder_us.n_traj_slices == 13
    assert builder_cn.n_traj_slices == 8

    def _make_records(future_shock: float) -> dict[str, list[dict[str, object]]]:
        recs: dict[str, list[dict[str, object]]] = {}
        for tf in INTRADAY_TIMEFRAMES:
            # 13 sequential intraday sub-bars on 2023-06-14 + poisoned next-day bar
            n_b = 13 if tf in ("30m", "15m", "5m", "1m") else 4
            tf_list: list[dict[str, object]] = []
            px = 180.0
            for idx in range(n_b):
                delta = 0.25 if (idx % 2 == 0) else -0.10
                nxt = px + delta
                tf_list.append(
                    dict(
                        ticker="AAPL",
                        session_date="2023-06-14",
                        bar_idx=idx,
                        open=px,
                        high=max(px, nxt) + 0.35,
                        low=min(px, nxt) - 0.20,
                        close=nxt,
                        volume=10000.0 + 500.0 * idx,
                        vwap=0.5 * (px + nxt),
                    )
                )
                px = nxt
            tf_list.append(
                dict(
                    ticker="AAPL",
                    session_date="2023-06-15",
                    bar_idx=0,
                    open=px * future_shock,
                    high=px * 1.2 * future_shock,
                    low=px * 0.8,
                    close=px * 1.15 * future_shock,
                    volume=99999.0,
                    vwap=px * future_shock,
                )
            )
            recs[tf] = tf_list
        recs["1d"] = [
            dict(
                ticker="AAPL",
                session_date="2023-06-14",
                open=180.0,
                high=183.5,
                low=179.5,
                close=182.5,
                volume=500000.0,
                rv_5m=0.015,
            )
        ]
        recs["1w"] = [
            dict(
                ticker="AAPL",
                last_date="2023-06-09",
                open=175.0,
                high=180.0,
                low=174.0,
                close=179.0,
                volume=2.5e6,
                n_trading_days=5,
                realized_vol_daily=0.014,
            ),
            dict(
                ticker="AAPL",
                last_date="2023-06-16",
                open=179.0,
                high=250.0 * future_shock,
                low=120.0,
                close=240.0 * future_shock,
                volume=9.0e6,
                n_trading_days=5,
                realized_vol_daily=0.25,
            ),
        ]
        recs["1mo"] = [
            dict(
                ticker="AAPL",
                last_date="2023-05-31",
                open=168.0,
                high=178.0,
                low=165.0,
                close=176.0,
                volume=1.1e7,
                n_trading_days=22,
                realized_vol_daily=0.016,
            ),
            dict(
                ticker="AAPL",
                last_date="2023-06-30",
                open=176.0,
                high=300.0 * future_shock,
                low=100.0,
                close=290.0 * future_shock,
                volume=5.0e7,
                n_trading_days=21,
                realized_vol_daily=0.35,
            ),
        ]
        recs["1y"] = [
            dict(
                ticker="AAPL",
                last_date="2022-12-30",
                open=178.0,
                high=182.0,
                low=125.0,
                close=130.0,
                volume=2.0e8,
                n_trading_days=251,
                realized_vol_daily=0.022,
            ),
            dict(
                ticker="AAPL",
                last_date="2023-12-29",
                open=130.0,
                high=500.0 * future_shock,
                low=90.0,
                close=495.0 * future_shock,
                volume=9.0e8,
                n_trading_days=250,
                realized_vol_daily=0.50,
            ),
        ]
        return recs

    f_a, m_a, meta_a = builder_us.build_session_tensor_from_records(
        tickers=["AAPL"], session_date="2023-06-14", bars_by_tf=_make_records(1.0)
    )
    f_b, m_b, meta_b = builder_us.build_session_tensor_from_records(
        tickers=["AAPL"], session_date="2023-06-14", bars_by_tf=_make_records(9.5)
    )
    assert f_a.shape == (1, 10, 16) and m_a.shape == (1, 10)
    assert meta_a["traj_features"].shape == (1, 13, 6)
    assert meta_a["traj_mask"].shape == (1, 13)
    assert float(m_a.sum()) == 10.0 and float(meta_a["traj_mask"].sum()) == 13.0
    # Verify institutional microstructure channels populated & finite (Parkinson/GK/Amihud/VPIN/DD)
    assert np.isfinite(f_a).all() and np.isfinite(meta_a["traj_features"]).all()
    assert float(f_a[0, 0, 2]) > 0.0  # parkinson_vol > 0
    assert float(f_a[0, 0, 3]) > 0.0  # garman_klass_vol > 0
    assert float(f_a[0, 0, 5]) > 0.0  # amihud_illiquidity > 0
    assert float(f_a[0, 0, 9]) > 0.0  # vpin_orderflow_toxicity > 0
    # Exact 0.00e+00 anti-lookahead invariance under massive unfinished bar mutation!
    assert float(np.max(np.abs(f_a - f_b))) == 0.0
    assert float(np.max(np.abs(m_a - m_b))) == 0.0
    assert float(np.max(np.abs(meta_a["traj_features"] - meta_b["traj_features"]))) == 0.0

    # Pre-1992 century scenario: intraday 1m..4h absent -> 0% synthetic fill on TFs & trajectory!
    pre1992_recs = {
        "1d": [
            dict(
                ticker="IBM",
                session_date="1987-10-19",
                open=120.0,
                high=121.0,
                low=95.0,
                close=96.0,
                volume=8.0e6,
            )
        ],
        "1w": [
            dict(
                ticker="IBM",
                last_date="1987-10-16",
                open=135.0,
                high=136.0,
                low=120.0,
                close=121.0,
                volume=2.0e7,
                n_trading_days=5,
                realized_vol_daily=0.03,
            )
        ],
    }
    f_c, m_c, meta_c = builder_us.build_session_tensor_from_records(
        tickers=["IBM"], session_date="1987-10-19", bars_by_tf=pre1992_recs
    )
    assert float(m_c[0, :6].sum()) == 0.0
    assert float(np.max(np.abs(f_c[0, :6, :]))) == 0.0
    assert float(meta_c["traj_mask"].sum()) == 0.0
    assert float(np.max(np.abs(meta_c["traj_features"]))) == 0.0
    assert m_c[0, 6] == 1.0 and m_c[0, 7] == 1.0

    with pytest.raises(ValueError, match="2024 SEAL VIOLATION"):
        builder_us.build_session_tensor_from_records(
            tickers=["AAPL"], session_date="2024-01-02", bars_by_tf={}
        )


def test_multiscale_10tf_fusion_adapter_full_multimodal_syncs_dynamo_gradcheck_and_edges() -> None:
    """Verify MultiScale10TFFusionAdapter with 10-TF + 13/8 traj + 14-dim QuantMind hooks."""
    torch.manual_seed(42)
    cfg = MultiScale10TFConfig(
        n_timeframes=10,
        in_channels=16,
        traj_channels=6,
        quantmind_dim=14,
        hidden_dim=32,
        n_heads=4,
    )
    adapter = MultiScale10TFFusionAdapter(cfg)

    # 1. Live step-0 finite gradients on 100% of params (10-TF + 13-slice US traj + 14-dim QM)
    x = torch.randn(48, 10, 16, requires_grad=True)
    om = torch.ones(48, 10)
    om[:, :2] = 0.0
    traj_us = torch.randn(48, 13, 6, requires_grad=True)
    tmask_us = torch.ones(48, 13)
    qm = torch.randn(48, 14, requires_grad=True)
    qm_mask = torch.ones(48, 1)
    base = torch.randn(48, 32, requires_grad=True)
    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
        out, diag = adapter(
            x,
            om,
            traj_features=traj_us,
            traj_mask=tmask_us,
            quantmind_features=qm,
            quantmind_mask=qm_mask,
            base_latent=base,
        )
        out.square().mean().backward()
    assert out.shape == (48, 32) and out.dtype == torch.float32
    assert torch.isfinite(out).all()
    assert float(diag["scale_weights"].detach()[:, :2].abs().max()) == 0.0
    assert float(diag["traj_weight"].detach()) > 0.0
    assert float(diag["quantmind_weight"].detach()) > 0.0
    for name, p in adapter.named_parameters():
        assert p.grad is not None, f"Missing grad on {name}"
        assert torch.isfinite(p.grad).all(), f"Non-finite grad on {name}"
        assert float(p.grad.abs().max()) > 0.0, f"Zero grad on {name}"

    # Verify CN 8-slice trajectory & optional traj=None / qm=None modes seamlessly
    adapter.eval()
    with torch.no_grad(), ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
        o_cn, d_cn = adapter(
            torch.randn(16, 10, 16),
            torch.ones(16, 10),
            traj_features=torch.randn(16, 8, 6),
            traj_mask=torch.ones(16, 8),
        )
        o_none, d_none = adapter(torch.randn(16, 10, 16), torch.ones(16, 10))
    assert torch.isfinite(o_cn).all() and float(d_cn["quantmind_weight"]) == 0.0
    assert torch.isfinite(o_none).all() and float(d_none["traj_weight"]) == 0.0

    # 2. Noise-precision gate: noisy jump scale (ch 7 = +1.0) gets lower weight than clean (0.0)
    x_jn = torch.zeros(16, 10, 16)
    x_jn[:, :, 0] = 0.02
    x_jn[:, 0, 7] = 1.0  # 1m pure jump noise
    x_jn[:, 6, 7] = 0.0  # 1d clean continuous diffusion
    with torch.no_grad():
        _, d_n = adapter(x_jn, torch.ones(16, 10))
    w_1m = float(d_n["scale_weights"][:, 0].mean())
    w_1d = float(d_n["scale_weights"][:, 6].mean())
    assert w_1d > w_1m, f"Expected clean 1d weight ({w_1d}) > jump-noisy 1m weight ({w_1m})"

    # 3. Exact FP64 torch.autograd.gradcheck across 10-TF + trajectory + QuantMind inputs
    torch.manual_seed(9)
    ad64 = MultiScale10TFFusionAdapter(
        MultiScale10TFConfig(
            n_timeframes=10,
            in_channels=16,
            traj_channels=6,
            quantmind_dim=14,
            hidden_dim=8,
            n_heads=2,
        )
    ).double()
    x64 = (torch.randn(4, 10, 16, dtype=torch.float64) * 0.5).requires_grad_(True)
    tr64 = (torch.randn(4, 8, 6, dtype=torch.float64) * 0.5).requires_grad_(True)
    qm64 = (torch.randn(4, 14, dtype=torch.float64) * 0.5).requires_grad_(True)
    om64 = torch.ones(4, 10, dtype=torch.float64)
    tm64 = torch.ones(4, 8, dtype=torch.float64)
    qmask64 = torch.ones(4, 1, dtype=torch.float64)
    assert torch.autograd.gradcheck(
        lambda a, b, c: ad64(
            a,
            om64,
            traj_features=b,
            traj_mask=tm64,
            quantmind_features=c,
            quantmind_mask=qmask64,
        )[0],
        (x64, tr64, qm64),
        eps=1e-6,
        atol=1e-4,
        rtol=1e-3,
    )

    # 4. Edge immunity: N=0, N=1, NaN/Inf/1e20, 100% missingness, N=6000 zero-sync
    adapter.train()
    for n_edge in (0, 1):
        xe = torch.randn(n_edge, 10, 16, requires_grad=True)
        adapter.zero_grad(set_to_none=True)
        with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
            oe, _ = adapter(xe, torch.ones(n_edge, 10))
            oe.sum().backward()
        assert oe.shape == (n_edge, 32) and torch.isfinite(oe).all()
        assert xe.grad is not None and torch.isfinite(xe.grad).all()

    x_adv = torch.randn(16, 10, 16)
    x_adv[0, 0, 0] = float("nan")
    x_adv[1, 3, 2] = float("inf")
    x_adv[2, 5, 1] = float("-inf")
    x_adv[3, 6, 0] = 1.0e20
    x_adv[4, 7, 3] = -1.0e20
    with torch.no_grad(), ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
        o_adv, _ = adapter(x_adv, torch.ones(16, 10))
        o_zero_obs, _ = adapter(x_adv, torch.zeros(16, 10))
    assert torch.isfinite(o_adv).all()
    assert torch.isfinite(o_zero_obs).all()
    assert float(o_zero_obs.abs().max()) == 0.0

    x_6k = torch.randn(6000, 10, 16, dtype=torch.float32)
    tr_6k = torch.randn(6000, 13, 6, dtype=torch.float32)
    qm_6k = torch.randn(6000, 14, dtype=torch.float32)
    with torch.no_grad(), ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
        o_6k, _ = adapter(
            x_6k,
            torch.ones(6000, 10, dtype=torch.float32),
            traj_features=tr_6k,
            traj_mask=torch.ones(6000, 13, dtype=torch.float32),
            quantmind_features=qm_6k,
            quantmind_mask=torch.ones(6000, 1, dtype=torch.float32),
        )
    assert o_6k.shape == (6000, 32) and o_6k.dtype == torch.float32 and torch.isfinite(o_6k).all()

    # 5. Zero torch.compile / Dynamo graph breaks (with full 10-TF + trajectory + QuantMind)
    adapter.eval()
    exp = torch._dynamo.explain(adapter)(
        torch.randn(16, 10, 16),
        torch.ones(16, 10),
        traj_features=torch.randn(16, 13, 6),
        traj_mask=torch.ones(16, 13),
        quantmind_features=torch.randn(16, 14),
        quantmind_mask=torch.ones(16, 1),
    )
    assert exp.graph_break_count == 0, f"Dynamo graph breaks: {exp.break_reasons}"

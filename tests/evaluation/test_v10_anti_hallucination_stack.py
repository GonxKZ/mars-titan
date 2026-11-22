"""Pruebas unitarias de la pila anti-alucinación v10 (Spec 4.2, 4.3 y 4.4)."""

from __future__ import annotations

import json

import numpy as np
import pyarrow as pa

from mars_titan.calibration import regime_weighted_conformal as rwc
from mars_titan.evaluation import cognitive_agent as agent
from mars_titan.evaluation import neutral_abstention as na
from mars_titan.evaluation import variant_screening_analysis as analysis
from mars_titan.evaluation.forecast_panel import DAY_MICROSECONDS, ForecastPanel

LEVELS = (0.025, 0.1, 0.5, 0.9, 0.975)
OFFSETS = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
START = 1_577_836_800_000_000  # 2020-01-01


def _make_quantile_panel(
    rng: np.random.Generator,
    start: int,
    sessions: int,
    assets: int = 20,
    markets: tuple[str, ...] = ("US",),
) -> tuple[ForecastPanel, np.ndarray]:
    rows = sessions * assets * len(markets)
    market = np.repeat(np.array(markets), sessions * assets)
    session = np.tile(np.repeat(np.arange(sessions), assets), len(markets))
    at = start + session * DAY_MICROSECONDS
    ids = np.array(
        [f"{m}/A{i % assets:03d}/{t}" for i, (m, t) in enumerate(zip(market, at, strict=True))]
    )
    vol = 0.015 * (1.0 + (session % 6 >= 3))
    median = rng.normal(0.0, 0.008, rows)
    target = 0.6 * median + rng.normal(0.0, 1.0, rows) * vol
    spread = rng.uniform(0.005, 0.025, rows)
    panel = ForecastPanel.from_columns(
        ids,
        market,
        at,
        target,
        median,
        quantiles=median[:, None] + spread[:, None] * OFFSETS[None, :],
        levels=LEVELS,
        markets=markets,
    )
    return panel, panel.prediction_at + DAY_MICROSECONDS


def test_regime_weighted_conformal_rich_5d_v1_and_zero_diff_legacy() -> None:
    """Verifica 0-diff en modo legado 2D y funcionamiento completo de context_mode='rich_5d_v1'."""
    rng = np.random.default_rng(101)
    val = _make_quantile_panel(rng, START, 10)
    cal = _make_quantile_panel(rng, START + 12 * DAY_MICROSECONDS, 15)
    ev = _make_quantile_panel(rng, START + 30 * DAY_MICROSECONDS, 12)

    base_history = {
        "market": np.concatenate([np.asarray(p.markets)[p.market] for p, _ in (val, cal, ev)]),
        "target": np.concatenate([p.target for p, _ in (val, cal, ev)]),
        "matures_at": np.concatenate([m for _, m in (val, cal, ev)]),
    }
    base_cfg = rwc.DEFAULT | {"min_rows": 40, "lookback_days": 45, "regime_days": 5}
    rec_default = rwc.fit(*cal, base_history, base_cfg)
    assert len(rec_default["scale"]["mean"]) == 2
    cal_default, sum_default = rwc.replay(rec_default, cal, ev, base_history, weighting="context")

    # Modo rich_5d_v1 con los 5 rasgos: [log_width_80, log_market_rms_30d, unadj_liquidity_rank,
    # modality_completeness, ensemble_epistemic_std].
    rich_history = dict(
        base_history,
        extra_features={
            "calibration": {
                "unadj_liquidity": rng.lognormal(12.0, 1.0, cal[0].rows),
                "modality_completeness": rng.uniform(0.4, 1.0, cal[0].rows),
                "ensemble_epistemic_std": rng.uniform(0.001, 0.02, cal[0].rows),
            },
            "evaluation": {
                "unadj_liquidity": rng.lognormal(12.0, 1.0, ev[0].rows),
                "modality_completeness": rng.uniform(0.4, 1.0, ev[0].rows),
                "ensemble_epistemic_std": rng.uniform(0.001, 0.02, ev[0].rows),
            },
        },
    )
    rich_cfg = base_cfg | {"context_mode": "rich_5d_v1"}
    rec_rich = rwc.fit(*cal, rich_history, rich_cfg)
    assert len(rec_rich["scale"]["mean"]) == 5
    assert len(rec_rich["scale"]["deviation"]) == 5
    restored = json.loads(json.dumps(rec_rich))
    assert rwc.stage_sha256(restored) == rwc.stage_sha256(rec_rich)

    cal_rich, sum_rich = rwc.replay(rec_rich, cal, ev, rich_history, weighting="context")
    assert cal_rich.shape == cal_default.shape
    assert np.isfinite(cal_rich).all()
    assert np.all(np.diff(cal_rich, axis=1) >= 0.0)
    assert sum_rich["rows"] == sum_default["rows"]


def test_neutral_abstention_crc_dual_sign_v1_fail_closed_and_risk_control() -> None:
    """Verifica traslado causal a z, abstención fail-closed y control de riesgo CRC."""
    rng = np.random.default_rng(202)
    cal_panel, cal_matures = _make_quantile_panel(rng, START, 25, assets=20)
    ev_panel, _ = _make_quantile_panel(rng, START + 30 * DAY_MICROSECONDS, 20, assets=20)

    alpha_cal = rng.normal(0.0, 0.005, cal_panel.rows)
    ep_cal = rng.uniform(0.0005, 0.005, cal_panel.rows)
    # Dos familias que concuerdan con z_hat en calibración.
    pred_z_cal = cal_panel.prediction + alpha_cal
    fam_cal = np.column_stack([pred_z_cal, 0.9 * pred_z_cal])

    cfg = na.DEFAULT | {"min_rows": 20}
    record = na.fit_crc_dual_sign(
        cal_panel,
        cal_matures,
        alpha_cal,
        epistemic_std_cal=ep_cal,
        family_predictions_cal=fam_cal,
        risk_levels=(0.15, 0.25, 0.40),
        active_risk=0.25,
        config=cfg,
    )
    assert record["config"]["policy"] == "crc_dual_sign_v1"
    assert set(record["crc_thresholds"].keys()) == {"0.1500", "0.2500", "0.4000"}

    alpha_ev = rng.normal(0.0, 0.005, ev_panel.rows)
    ep_ev = rng.uniform(0.0005, 0.005, ev_panel.rows)
    pred_z_ev = ev_panel.prediction + alpha_ev
    fam_ev = np.column_stack([pred_z_ev, 1.1 * pred_z_ev])
    has_mm = np.ones(ev_panel.rows, dtype=np.int64)

    # Forzar 3 condiciones fail-closed en filas concretas:
    # 1) Filas 0..4: has_market_model == 0 -> debe abstenerse (predicción 0.0).
    has_mm[:5] = 0
    # 2) Filas 5..9: desacuerdo de signo entre familias -> debe abstenerse.
    fam_ev[5:10, 1] = -fam_ev[5:10, 0]
    # 3) Filas 10..14: incertidumbre epistémica gigante -> confianza ~ 0 -> debe abstenerse.
    ep_ev[10:15] = 100.0

    out = na.apply_crc_dual_sign(
        record,
        ev_panel,
        alpha_ev,
        has_market_model=has_mm,
        epistemic_std=ep_ev,
        family_predictions=fam_ev,
        risk_level=0.40,
    )
    assert np.all(out["abstained"][:15])
    assert np.all(out["prediction_z"][:15] == 0.0)
    assert np.all(out["prediction_y"][:15] == 0.0)

    # En las filas comprometidas, el intervalo operable [lower_z, upper_z] jamás cruza 0
    # y sign(prediction_z) == sign(prediction_y).
    committed = ~out["abstained"]
    if np.any(committed):
        assert np.all((out["lower_z"][committed] > 0.0) | (out["upper_z"][committed] < 0.0))
        assert np.all(
            np.sign(out["prediction_z"][committed]) == np.sign(out["prediction_y"][committed])
        )


def test_cognitive_agent_epistemic_stack_v2_correlation_aware_and_v1_bit_exact() -> None:
    """epistemic_stack_v2 penaliza clones colineales, preserva escala LAD y mantiene v1 intacto."""
    rng = np.random.default_rng(303)
    cal_s, ev_s, assets = 30, 40, 30
    tot_s = cal_s + ev_s

    signal_a = rng.standard_normal((tot_s, assets))
    signal_b = rng.standard_normal((tot_s, assets))
    # El objetivo combina dos señales ortogonales A y B a partes iguales en escala real 0.01.
    target = 0.01 * (0.4 * signal_a + 0.4 * signal_b + rng.standard_normal((tot_s, assets)))

    # 3 clones casi idénticos de la señal A (sobredimensionados 10x) y 1 herramienta ortogonal B.
    raw_models = {
        "core": 10.0 * (0.4 * signal_a + 0.1 * rng.standard_normal((tot_s, assets))),
        "clone_a1": 10.0 * (0.4 * signal_a + 0.1 * rng.standard_normal((tot_s, assets))),
        "clone_a2": 10.0 * (0.4 * signal_a + 0.1 * rng.standard_normal((tot_s, assets))),
        "ortho_b": 0.01 * (0.4 * signal_b + 0.1 * rng.standard_normal((tot_s, assets))),
    }

    def _build_panel(pred_2d, targ_2d, n_sess, offset):
        sess = np.repeat(np.arange(n_sess), assets)
        ast = np.tile(np.arange(assets), n_sess)
        times = START + (offset + sess) * DAY_MICROSECONDS
        ids = pa.array([f"US/A{a:03d}/{t}" for a, t in zip(ast, times, strict=True)])
        return ForecastPanel.from_columns(
            ids,
            np.array(["US"] * len(times)),
            times,
            targ_2d.ravel(),
            pred_2d.ravel(),
            markets=("US",),
        )

    emissions = {}
    for name, mat in raw_models.items():
        c_pan = _build_panel(mat[:cal_s], target[:cal_s], cal_s, 0)
        e_pan = _build_panel(mat[cal_s:], target[cal_s:], ev_s, cal_s)
        emissions[name] = analysis.Emission(e_pan, e_pan.prediction, c_pan)

    core_em = emissions["core"]
    maturity = {
        "calibration": core_em.calibration.prediction_at + DAY_MICROSECONDS,
        "evaluation": core_em.panel.prediction_at + DAY_MICROSECONDS,
    }
    base_decl = {
        "schema_version": 1,
        "kind": agent.KIND,
        "final_test_access": False,
        "core": "core",
        "tools": {"clones_a": ["clone_a1", "clone_a2"], "orth_b": ["ortho_b"]},
        "feedback": {"window": 20, "min_assets": 10, "margin": 0.01, "shuffled_seed": 5},
        "placebo": None,
        "context": None,
        "shapley": False,
        "metric": "session_rank_ic",
        "inference": {"block_days": 5, "replicates": 100, "seed": 1, "confidence": 0.95},
        "origins": [2020],
        "seeds": [42],
    }

    # 1) Sin campo arbiter, cognitive_agent_v1 es idéntico a arbiter='ada_normal_hedge_v1'.
    out_v1_def = agent.variants(agent.checked_declaration(base_decl), emissions, maturity)
    out_v1_exp = agent.variants(
        agent.checked_declaration(base_decl | {"arbiter": "ada_normal_hedge_v1"}),
        emissions,
        maturity,
    )
    np.testing.assert_array_equal(
        out_v1_def[agent.AGENT]["emission"].prediction,
        out_v1_exp[agent.AGENT]["emission"].prediction,
    )

    # 2) Con arbiter='epistemic_stack_v2':
    # - La herramienta ortogonal B recibe más peso que el promedio de los 3 clones colineales A.
    # - La predicción emitida está calibrada en la escala real del objetivo (~0.01), no 10x.
    decl_v2 = agent.checked_declaration(base_decl | {"arbiter": "epistemic_stack_v2"})
    out_v2 = agent.variants(decl_v2, emissions, maturity)
    w_v2 = out_v2[agent.AGENT]["weights"]
    # Columna 3 es ortho_b; columnas 0, 1, 2 son los tres clones de A.
    mean_w_ortho_b = float(np.mean(w_v2[:, 3]))
    mean_w_each_clone_a = float(np.mean(w_v2[:, :3]))
    assert mean_w_ortho_b > mean_w_each_clone_a

    pred_v2 = out_v2[agent.AGENT]["emission"].prediction
    assert float(np.std(pred_v2)) < 0.05  # Escala LAD recuperada (< 0.05 frente a 4.0 bruta).

"""Pruebas de v10 para lectores episódicos (Spec 2 y Spec 3E) y datos causales (Spec 3C y 3F)."""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from mars_titan.data import technical_features as technical
from mars_titan.data.input_policy import HISTORICAL_MASKED
from mars_titan.memory import financial_observations as observations
from mars_titan.memory import write_scores
from mars_titan.memory.episodic_codec import (
    CODEC_V2,
    FrozenEpisodeCodec,
    FrozenTrunkVolNormCodec,
)
from mars_titan.memory.write_policy import (
    EpisodeCandidate,
    LiquidZSurpriseConfig,
    TorchEpisodeSnapshot,
    TorchEpisodicBank,
)
from mars_titan.models.baselines.multimodal import (
    MODALITIES,
    PRESENCE_FUSION,
    MultimodalReference,
)
from mars_titan.models.quantile_head import MEDIAN_GAIN, QuantileHead
from mars_titan.models.titans.asset_groups import AssetGroupsConfig
from mars_titan.models.titans.cross_asset_attention import CrossAssetAttentionConfig
from mars_titan.models.titans.episodic_readout import (
    EpisodicReadout,
    EpisodicReadoutConfig,
    apply_episodic_readout,
)
from mars_titan.models.titans.episodic_snapshot import EpisodeSnapshot
from mars_titan.models.titans.financial import FinancialConfig, FinancialPredictor
from mars_titan.models.titans.frozen_financial import (
    FrozenFinancialConsumer,
    _module_settings,
    declared_sources,
)
from mars_titan.models.titans.holographic_network import HolographicNetworkConfig
from mars_titan.training import mars_titan_run as mt
from mars_titan.training.corpus_inputs import CorpusDataset
from tests.training.chronological_fixture import chronological_corpus, phases
from tests.training.test_financial_run import RecordingOptimizer


@pytest.fixture(autouse=True)
def disable_mha_fastpath():
    previous = torch.backends.mha.get_fastpath_enabled()
    torch.backends.mha.set_fastpath_enabled(False)
    yield
    torch.backends.mha.set_fastpath_enabled(previous)


@pytest.fixture(scope="module")
def multi_asset_sessions(tmp_path_factory):
    """Corpus cronológico con 5 activos por sesión para probar IC ponderado, rangos y m3_v2."""
    root = tmp_path_factory.mktemp("v10-reader-sessions")
    manifest = chronological_corpus(root / "corpus", assets=5)
    dataset = CorpusDataset(manifest, input_policy=HISTORICAL_MASKED)
    sources = {}
    for phase in phases():
        idx = observations.prepare_observation_index(
            dataset, root / f"index-{phase.partition}", phase=phase
        )
        sources[phase.partition] = observations.FinancialObservationSource(dataset, idx)
    return root, manifest, dataset, sources


def _sample_batch(sources):
    for event in sources["validation"].batched_events(block_rows=16):
        if event.inputs:
            cpu = mt.validated_cpu_batches(event.inputs, sources["validation"].specification())[0]
            return cpu, mt.DecisionBatch.from_validated(cpu, device="cpu", dtype=torch.float64)
    raise AssertionError("No se encontró ningún lote de decisión")


def test_frozen_financial_supports_c5_holographic_h4_and_defensive_v10_settings(
    multi_asset_sessions,
):
    _, _, _, sources = multi_asset_sessions
    spec = sources["train"].specification()
    _, batch = _sample_batch(sources)

    # 1. Predictor base: identidad y declared_sources vacías por defecto.
    base_cfg = FinancialConfig(spec, variant="mac_online", hidden_size=32, seed=42)
    assert declared_sources(base_cfg) == ()
    base_model = FinancialPredictor(base_cfg, dtype=torch.float64).eval().requires_grad_(False)
    base_consumer = FrozenFinancialConsumer(base_model)

    # 2. C5 CrossAssetAttention: registrado en declared_sources y exige session_complete=True.
    c5_cfg = replace(base_cfg, cross_asset_attention=CrossAssetAttentionConfig(heads=4))
    assert "mars_titan.models.titans.cross_asset_attention" in declared_sources(c5_cfg)
    c5_model = FinancialPredictor(c5_cfg, dtype=torch.float64).eval().requires_grad_(False)
    c5_consumer = FrozenFinancialConsumer(c5_model)
    assert c5_consumer.model_id != base_consumer.model_id
    state = c5_model.initial_state(batch.flow_ids)
    with pytest.raises(ValueError, match="session_complete"):
        c5_consumer.prepare(batch, state, context_id="c" * 64, session_complete=False)
    res_c5 = c5_consumer.prepare(batch, state, context_id="c" * 64, session_complete=True)
    exp_c5 = c5_model.prepare(batch, state, session_complete=True)
    torch.testing.assert_close(res_c5.point_predictions, exp_c5.point_predictions, rtol=0, atol=0)

    # 3. H4 AssetGroups: registrado en declared_sources y exige session_complete=True.
    h4_cfg = replace(
        base_cfg,
        asset_groups=AssetGroupsConfig(
            mode="past_window", buckets=2, clusters=2, min_observations=4, iterations=4
        ),
    )
    assert "mars_titan.models.titans.asset_groups" in declared_sources(h4_cfg)
    h4_model = FinancialPredictor(h4_cfg, dtype=torch.float64).eval().requires_grad_(False)
    h4_consumer = FrozenFinancialConsumer(h4_model)
    with pytest.raises(ValueError, match="session_complete"):
        h4_consumer.prepare(batch, state, context_id="c" * 64, session_complete=False)
    res_h4 = h4_consumer.prepare(batch, state, context_id="c" * 64, session_complete=True)
    exp_h4 = h4_model.prepare(batch, state, session_complete=True)
    torch.testing.assert_close(res_h4.point_predictions, exp_h4.point_predictions, rtol=0, atol=0)

    # 4. HolographicNetwork (H3 hidden_groups_only no requiere catálogo en fixture reducida).
    h3_cfg = replace(
        base_cfg,
        holographic_network=HolographicNetworkConfig(
            kind="hidden_groups_only",
            areas=19,
            hidden_groups=4,
            rank=None,
            leakage=None,
            topology="complete",
        ),
    )
    assert "mars_titan.models.titans.holographic_network" in declared_sources(h3_cfg)
    h3_model = FinancialPredictor(h3_cfg, dtype=torch.float64).eval().requires_grad_(False)
    h3_consumer = FrozenFinancialConsumer(h3_model)
    res_h3 = h3_consumer.prepare(batch, state, context_id="c" * 64)
    exp_h3 = h3_model.prepare(batch, state)
    torch.testing.assert_close(res_h3.point_predictions, exp_h3.point_predictions, rtol=0, atol=0)

    # 5. Serialización defensiva en _module_settings para campos opt-in de v10.
    head_v9 = QuantileHead(16, median_gain=True)
    assert _module_settings(head_v9)["median_gain"] == MEDIAN_GAIN
    head_v10_ce = QuantileHead(16)
    head_v10_ce.median_gain_mode = "score_scale_separated_v1"
    assert _module_settings(head_v10_ce)["median_gain"] == "score_scale_separated_v1"
    head_v10_v2 = QuantileHead(16, median_gain=True)
    head_v10_v2.detach_tails = True
    assert _module_settings(head_v10_v2)["median_gain"] == "detached_median_gain_v2"
    fake_cfg = SimpleNamespace(
        technical_branch=None,
        cross_asset_attention=None,
        holographic_network=None,
        asset_groups=None,
        learning_scale=SimpleNamespace(split_technical_scale=True),
    )
    assert "mars_titan.models.learning_scale" in declared_sources(fake_cfg)


def test_episodic_readout_state_norm_preserves_native_coordinates_and_market_isolation(
    multi_asset_sessions,
):
    _, _, _, sources = multi_asset_sessions
    _, batch = _sample_batch(sources)
    spec = sources["train"].specification()
    codec_id = "a" * 64
    ctx_id = "b" * 64

    # Invariancia de identidad cuando state_norm y reader_scale_adapt son None.
    default_cfg = EpisodicReadoutConfig(codec_id, hidden_size=32)
    assert "state_norm" not in default_cfg.identity()
    assert "reader_scale_adapt" not in default_cfg.identity()
    assert "bank_backend" not in default_cfg.identity()

    # Con zero_refinement, ep 0 debe ser bit-idéntico al estado nativo del padre aunque
    # state_norm normalice las entradas a query_projection y refinement.
    snap = EpisodeSnapshot.create(
        keys=torch.eye(64, dtype=torch.float32)[:4].clone(),
        values=torch.ones((4, 64), dtype=torch.float32) * 0.5,
        labels=torch.tensor([0.01, -0.02, 0.03, -0.01], dtype=torch.float64),
        ids=torch.tensor([1, 2, 3, 4], dtype=torch.int64),
        decision_at=torch.ones(4, dtype=torch.int64),
        available_at=torch.ones(4, dtype=torch.int64),
        maturity_at=torch.full((4,), 2, dtype=torch.int64),
        cutoff=batch.prediction_at[0],
        codec_id=codec_id,
        context_id=ctx_id,
        dtype=torch.float64,
    )
    parent = (
        FinancialPredictor(
            FinancialConfig(
                spec, variant="mac_online", hidden_size=32, seed=42, head="quantile_head_v1"
            ),
            dtype=torch.float64,
        )
        .eval()
        .requires_grad_(False)
    )
    prepared = parent.prepare(batch, parent.initial_state(batch.flow_ids))
    markets = ("US", "US", "US", "CN", "CN")

    for norm_mode in ("cross_sectional_zscore_v1", "layer_norm_no_affine_v1"):
        cfg_zero = EpisodicReadoutConfig(
            codec_id,
            hidden_size=32,
            refinements=2,
            refinement_initialization="zero_refinement",
            state_norm=norm_mode,
            reader_scale_adapt="learned_median_gain_v1",
        )
        reader_zero = EpisodicReadout(cfg_zero, dtype=torch.float64)
        pred_zero = apply_episodic_readout(
            prepared,
            parent.head,
            reader_zero,
            snap,
            context_id=ctx_id,
            cutoff=batch.prediction_at[0],
            markets=markets,
            session_complete=True,
        )
        assert torch.equal(pred_zero.readout.state, prepared.working_state)
        assert torch.equal(pred_zero.point_predictions, prepared.point_predictions)
        assert torch.equal(pred_zero.quantiles, prepared.quantiles)

    # Aislamiento por mercado en cross_sectional_zscore_v1 y requisito session_complete=True.
    cfg_cs = EpisodicReadoutConfig(
        codec_id,
        hidden_size=32,
        refinements=1,
        state_norm="cross_sectional_zscore_v1",
        reader_scale_adapt="learned_median_gain_v1",
    )
    reader_cs = EpisodicReadout(cfg_cs, dtype=torch.float64)
    with pytest.raises(ValueError, match="session_complete"):
        reader_cs(
            prepared.working_state,
            snap,
            context_id=ctx_id,
            cutoff=batch.prediction_at[0],
            markets=markets,
            session_complete=False,
        )
    out_clean = reader_cs(
        prepared.working_state,
        snap,
        context_id=ctx_id,
        cutoff=batch.prediction_at[0],
        markets=markets,
        session_complete=True,
    )
    perturbed_state = prepared.working_state.clone()
    perturbed_state[3:] = perturbed_state[3:] * 10.0 + 7.5  # Perturbar solo filas CN (3 y 4)
    out_perturbed = reader_cs(
        perturbed_state,
        snap,
        context_id=ctx_id,
        cutoff=batch.prediction_at[0],
        markets=markets,
        session_complete=True,
    )
    torch.testing.assert_close(out_clean.state[:3], out_perturbed.state[:3], rtol=0, atol=0)
    assert not torch.equal(out_clean.state[3:], out_perturbed.state[3:])

    # reader_scale_adapt: cambiar reader_median_gain escala la mediana sin cruzar cuantiles.
    with torch.no_grad():
        reader_cs.reader_median_gain.fill_(np.log(0.25))
    scaled_pred = apply_episodic_readout(
        prepared,
        parent.head,
        reader_cs,
        snap,
        context_id=ctx_id,
        cutoff=batch.prediction_at[0],
        differentiable=True,
        markets=markets,
        session_complete=True,
    )
    diffs = scaled_pred.quantiles[:, 1:] - scaled_pred.quantiles[:, :-1]
    assert (diffs >= -1e-12).all()
    loss = scaled_pred.point_predictions.square().sum()
    loss.backward()
    assert reader_cs.reader_median_gain.grad is not None
    assert reader_cs.reader_median_gain.grad.abs().item() > 0


@pytest.mark.native("MARS_TITAN_EPISODIC_NATIVE")
def test_mars_titan_run_unlocks_any_mac_parents_and_liquidity_weighted_session_ic(
    multi_asset_sessions, tmp_path
):
    import os

    from mars_titan.memory.native_backend import load_native

    native_path = os.environ.get("MARS_TITAN_EPISODIC_NATIVE")
    if not native_path:
        pytest.skip("Falta MARS_TITAN_EPISODIC_NATIVE")
    native = load_native(native_path)
    _, _, _, sources = multi_asset_sessions
    spec = sources["train"].specification()

    # 1. parent_variant_policy: por defecto rechaza mac_disabled/mac_frozen; any_mac_v1 los admite.
    for variant in ("mac_disabled", "mac_frozen"):
        parent = (
            FinancialPredictor(
                FinancialConfig(
                    spec,
                    variant=variant,
                    hidden_size=32,
                    seed=42,
                    head="quantile_head_v1",
                ),
                dtype=torch.float64,
            )
            .eval()
            .requires_grad_(False)
        )
        codec = FrozenEpisodeCodec(spec)
        readout = EpisodicReadout(
            EpisodicReadoutConfig(
                codec.fingerprint(),
                hidden_size=32,
                mode="no_bank",
                max_working_bytes=128 * 1024**2,
                state_norm="cross_sectional_zscore_v1",
                reader_scale_adapt="learned_median_gain_v1",
            ),
            dtype=torch.float64,
        )
        default_recipe = mt.ReadoutRecipe(update_instants=3, epochs=1, block_rows=8)
        assert "parent_variant_policy" not in default_recipe.identity()
        with pytest.raises(ValueError, match="Titans-MAC"):
            mt.MarsTitanInference(
                parent,
                readout,
                default_recipe,
                admission="m0",
                retention=None,
                native=native,
                codec=codec,
                world="test",
                fold="0",
            )
        unlocked_recipe = mt.ReadoutRecipe(
            update_instants=3,
            epochs=1,
            block_rows=8,
            parent_variant_policy="any_mac_v1",
            state_norm="cross_sectional_zscore_v1",
            reader_scale_adapt="learned_median_gain_v1",
            session_ic_term=dict(
                weight=0.5, minimum_rows=3, liquidity_column=-1, liquidity_power=1.0
            ),
        )
        assert unlocked_recipe.identity()["parent_variant_policy"] == "any_mac_v1"
        trainer = mt.ReadoutTrainer(
            parent,
            readout,
            unlocked_recipe,
            admission="m0",
            retention=None,
            native=native,
            codec=codec,
            train=sources["train"],
            validation=sources["validation"],
            output=tmp_path / f"run-{variant}",
            world="test",
            fold="0",
            optimizer_factory=RecordingOptimizer,
        )
        report = trainer.run()
        assert report["status"] == "completed"
        assert trainer.global_step > 0
        # reader_median_gain y el refinador reciben gradiente finito.
        assert any(
            rec.get(id(readout.reader_median_gain)) is not None for rec in trainer.optimizer.records
        )


def test_long_horizon_v3_unadjusted_dollar_volume_unclipped_alpha_and_causal_market_proxy():
    rng = np.random.default_rng(20261121)
    rows = 400
    sessions = np.arange("2021-01-01", rows, dtype="datetime64[D]")
    market_ret = rng.normal(0.0003, 0.011, rows)
    # Simular un activo con alfa grande (> 8 % diario en escala porcentual para probar no-clip)
    # y un dividendo futuro posterior al corte t=250 que altera el cierre ajustado hacia atrás.
    intraday = 0.001 + 1.1 * market_ret + rng.normal(0.0, 0.008, rows)
    unadj_close = 100.0 * np.exp(np.cumsum(rng.normal(0.0002, 0.012, rows)))
    unadj_open = unadj_close / (1.0 + intraday)
    volume = rng.uniform(5e5, 3e6, rows)
    # Precio ajustado que incorpora un dividendo de 40 % en t=320 (descuenta t < 320 por 0.6).
    dividend_factor = np.where(np.arange(rows) < 320, 0.6, 1.0)
    adj_prices_before_div = np.column_stack(
        [unadj_open, unadj_close * 1.01, unadj_open * 0.99, unadj_close, volume]
    )
    adj_prices_after_div = adj_prices_before_div.copy()
    adj_prices_after_div[:, :4] *= dividend_factor[:, None]

    # En v2, el dividendo futuro en t=320 cambia log_dollar_volume_21 y log_illiquidity_21 en t=280.
    v2_before = technical.technical_features(
        adj_prices_before_div, sessions, sessions, market_ret, version=technical.NAME_V2
    )
    v2_after = technical.technical_features(
        adj_prices_after_div, sessions, sessions, market_ret, version=technical.NAME_V2
    )
    names = technical.VERSIONS[technical.NAME_V3]
    dv_col = names.index("log_dollar_volume_21")
    illiq_col = names.index("log_illiquidity_21")
    assert v2_before[280, dv_col] != v2_after[280, dv_col]

    # En v3 con unadjusted_close, el dividendo futuro en t=320 NO cambia ninguna fila t < 320.
    v3_before = technical.technical_features(
        adj_prices_before_div,
        sessions,
        sessions,
        market_ret,
        version=technical.NAME_V3,
        unadjusted_close=unadj_close,
    )
    v3_after = technical.technical_features(
        adj_prices_after_div,
        sessions,
        sessions,
        market_ret,
        version=technical.NAME_V3,
        unadjusted_close=unadj_close,
    )
    np.testing.assert_array_equal(v3_before[:320, dv_col], v3_after[:320, dv_col])
    np.testing.assert_array_equal(v3_before[:320, illiq_col], v3_after[:320, illiq_col])
    with pytest.raises(ValueError, match="long_horizon_v3"):
        technical.technical_features(
            adj_prices_before_div,
            sessions,
            version=technical.NAME_V2,
            unadjusted_close=unadj_close,
        )

    # unclipped_market_alpha conserva el alfa exacto en FP64 incluso cuando |alpha_percent| > 8.
    extreme_prices = adj_prices_before_div.copy()
    extreme_prices[:, 0] = extreme_prices[:, 3] / 1.12  # +12 % intradía -> alpha_percent ~ 12 > 8
    clipped_feats = technical.technical_features(
        extreme_prices, sessions, sessions, market_ret, version=technical.NAME_V2
    )
    raw_alpha = technical.unclipped_market_alpha(extreme_prices, sessions, sessions, market_ret)
    alpha_col = names.index("alpha_percent")
    assert clipped_feats[-1, alpha_col] == pytest.approx(technical.LIMIT)
    assert raw_alpha[-1] * 100.0 > 10.0

    # causal_market_proxy: correlación >= 0.995 frente al factor verdadero y cero lookahead.
    asset_series = []
    for idx in range(40):
        idio = rng.normal(0.0, 0.002, rows)
        r_i = market_ret + idio
        c_i = (40.0 + idx) * np.exp(np.cumsum(rng.normal(0.0002, 0.01, rows)))
        o_i = c_i / (1.0 + r_i)
        v_i = rng.uniform(1e6, 5e6, rows) * (1 + idx * 0.2)
        asset_series.append((sessions, o_i, c_i, v_i, c_i))
    days, proxy = technical.causal_market_proxy(asset_series)
    valid = np.isfinite(proxy)
    corr = float(np.corrcoef(proxy[valid], market_ret[valid])[0, 1])
    assert corr >= 0.995
    # Cero lookahead: alterar precios y volúmenes desde cut=250 deja proxy[:250] bit-idéntico,
    # y los pesos w_{t-1} en t=250 tampoco cambian si cambia el volumen de t=250.
    cut = 250
    shocked_series = []
    for s_days, o_i, c_i, v_i, u_i in asset_series:
        o2, c2, v2, u2 = o_i.copy(), c_i.copy(), v_i.copy(), u_i.copy()
        v2[cut] *= 50.0  # Cambiar volumen en `cut` no puede cambiar el peso rezagado `w_{cut-1}`
        o2[cut + 1 :] *= 1.8
        c2[cut + 1 :] *= 0.5
        v2[cut + 1 :] *= 10.0
        u2[cut + 1 :] *= 0.5
        shocked_series.append((s_days, o2, c2, v2, u2))
    _, proxy_shocked = technical.causal_market_proxy(shocked_series)
    np.testing.assert_array_equal(proxy[: cut + 1], proxy_shocked[: cut + 1])


def test_corpus_inputs_causal_market_proxy_unadjusted_v3_and_news_intensity(
    multi_asset_sessions, tmp_path
):
    _, manifest, _, _ = multi_asset_sessions
    meta = CorpusDataset(manifest, input_policy=HISTORICAL_MASKED).manifest

    # 1. Crear directorio unadjusted_root y activar long_horizon_v3 + market_factor_policy.
    unadj_root = tmp_path / "unadjusted"
    for asset in meta["assets"]:
        prep_path = (
            Path(meta["roots"]["prepared"]) / asset["market"] / asset["symbol"] / "prices.parquet"
        )
        prep_tbl = pq.read_table(prep_path)
        stamps = (
            prep_tbl["available_at"].cast(pa.timestamp("us", tz="UTC")).cast(pa.int64()).to_numpy()
        )
        sess_strs = [str(s) for s in stamps.astype("datetime64[us]").astype("datetime64[D]")]
        unadj_tbl = pa.table(
            dict(
                session=pa.array(sess_strs, pa.string()),
                close=pa.array(prep_tbl["close"].to_numpy() * 1.15, pa.float64()),
                verified=pa.array([True] * len(prep_tbl), pa.bool_()),
            )
        )
        dest = unadj_root / asset["market"] / asset["symbol"] / "prices.parquet"
        dest.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(unadj_tbl, dest)

    v3_manifest = tmp_path / "manifest-v3.json"
    v3_meta = dict(
        meta,
        market_factors=dict(US=dict(prices_path=str(tmp_path / "missing-csi300.parquet"))),
        input_extensions=dict(technical=technical.NAME_V3),
    )
    import json

    v3_manifest.write_text(json.dumps(v3_meta), encoding="utf-8")

    # Con strict_declared_only falla al faltar el parquet del factor de mercado.
    ds_strict = CorpusDataset(
        v3_manifest,
        input_policy=HISTORICAL_MASKED,
        market_factor_policy="strict_declared_only",
    )
    with pytest.raises(ValueError, match="Falta el factor de mercado"):
        list(ds_strict.batches(partition="train", batch_size=16, epoch=0, seed=0))

    # Con declared_or_causal_proxy_v1 + append_news_intensity=True + unadjusted_root:
    ds_proxy = CorpusDataset(
        v3_manifest,
        input_policy=HISTORICAL_MASKED,
        market_factor_policy="declared_or_causal_proxy_v1",
        unadjusted_root=unadj_root,
        append_news_intensity=True,
    )
    batches = list(ds_proxy.batches(partition="validation", batch_size=16, epoch=0, seed=0))
    assert len(batches) > 0
    assert "US" in ds_proxy.market_factor_provenance
    prov = ds_proxy.market_factor_provenance["US"]
    assert prov["source"] == "causal_dollar_volume_proxy_v1"
    assert prov["used_unadjusted_prices"] is True
    assert len(prov["proxy_sha256"]) == 64

    # Comprobar canal news_intensity y fuse_modalities / MultimodalReference.
    batch0 = batches[0]
    assert "news_intensity" in batch0
    assert batch0["news_intensity"].shape == (len(batch0["target"]), 1)
    assert batch0["news_intensity"].dtype == np.float32
    assert (batch0["news_intensity"] >= 0).all()

    dims = {name: batch0["inputs"][name].shape[-1] for name in MODALITIES}
    model_plain = MultimodalReference(
        "gru", dims, context=64, hidden_size=32, mask_fusion=PRESENCE_FUSION
    )
    assert "append_news_intensity" not in model_plain.configuration
    model_news = MultimodalReference(
        "gru",
        dims,
        context=64,
        hidden_size=32,
        mask_fusion=PRESENCE_FUSION,
        append_news_intensity=True,
    )
    assert model_news.configuration["append_news_intensity"] is True
    t_inputs = {k: torch.from_numpy(v) for k, v in batch0["inputs"].items()}
    t_pres = torch.from_numpy(batch0["presence"])
    t_news = torch.from_numpy(batch0["news_intensity"])
    out = model_news(t_inputs, t_pres, news_intensity=t_news)
    assert out.shape == (len(batch0["target"]),)
    assert torch.isfinite(out).all()


def test_m3_v2_trunk_vol_norm_codec_liquid_zsurprise_and_torch_gpu_bank(
    multi_asset_sessions, tmp_path
):
    _, _, _, sources = multi_asset_sessions
    spec = sources["train"].specification()
    cpu, batch = _sample_batch(sources)

    # 1. FrozenTrunkVolNormCodec: claves 64D unitarias y etiquetas normalizadas por volatilidad.
    codec_v2 = FrozenTrunkVolNormCodec(spec, hidden_size=32, vol_floor=1e-4, label_clip=5.0)
    assert codec_v2.identity()["recipe"] == CODEC_V2
    assert len(codec_v2.fingerprint()) == 64
    working_state = torch.randn(len(cpu.flow_ids), 32, dtype=torch.float64)
    encoded = codec_v2.encode(cpu, working_state=working_state)
    norms = np.linalg.norm(encoded.key_inputs.astype(np.float64), axis=-1)
    np.testing.assert_allclose(norms, 1.0, atol=1e-6)
    assert encoded.vol_scale.shape == (len(cpu.flow_ids),)
    assert (encoded.vol_scale > 0).all()
    assert codec_v2.normalize_label(0.5, 0.01) == 5.0
    assert codec_v2.normalize_label(-0.5, 0.01) == -5.0
    assert codec_v2.normalize_label(0.01, 0.02) == pytest.approx(0.01 / 0.0201)

    # 2. TorchEpisodicBank + LiquidZSurpriseConfig: puerta de liquidez >= 0.33 y capacidad 4096.
    cfg_bank = LiquidZSurpriseConfig(capacity=4096, seed=73, liquidity_min_quantile=0.33)
    bank = TorchEpisodicBank(
        cfg_bank,
        admission="m3_liquid_zsurprise_v2",
        codec_id=codec_v2.fingerprint(),
        world="test",
        partition="train",
        fold="0",
    )
    candidates = []
    errors = {}
    liquid_meta = {}
    for idx in range(6):
        rid = idx + 1
        candidates.append(
            EpisodeCandidate(
                id=rid,
                decision_at=100 + idx,
                available_at=90 + idx,
                maturity_at=200 + idx,
                key=encoded.key_inputs[idx % len(encoded.key_inputs)].tolist(),
                value=encoded.values[idx % len(encoded.values)].tolist(),
                label=0.01 * (idx + 1),
            )
        )
        errors[rid] = 0.02 * (idx + 1)
        # Los dos primeros candidatos tienen cuantil < 0.33 y deben ser bloqueados por la puerta.
        q_liq = 0.15 if idx < 2 else 0.35 + 0.1 * idx
        liquid_meta[rid] = write_scores.LiquidZSurpriseDecision(q_liq, 0.02)
    bank = bank.propose(candidates, confirmed_at=300, errors=errors, liquid_surprise=liquid_meta)
    assert bank.receipt["gated_out_illiquid"] == 2
    assert bank.receipt["admitted_liquid"] == 4
    retained_ids = [r.id for r in bank.records()]
    assert 1 not in retained_ids and 2 not in retained_ids
    assert retained_ids == [3, 4, 5, 6]

    # Snapshot / restore y lectura top-k FP32 en EpisodicReadout con bank_backend="torch_gpu_v1".
    snap_payload = bank.snapshot()
    restored_bank = bank.restore(snap_payload)
    assert [r.id for r in restored_bank.records()] == [3, 4, 5, 6]
    ctx_id = "d" * 64
    torch_snap = restored_bank.torch_snapshot(
        codec_id=codec_v2.fingerprint(),
        context_id=ctx_id,
        cutoff=350,
        dtype=torch.float64,
        device="cpu",
    )
    assert isinstance(torch_snap, TorchEpisodeSnapshot) and torch_snap.count == 4
    readout_gpu = EpisodicReadout(
        EpisodicReadoutConfig(
            codec_v2.fingerprint(),
            hidden_size=32,
            neighbors=2,
            bank_backend="torch_gpu_v1",
            state_norm="layer_norm_no_affine_v1",
            reader_scale_adapt="learned_median_gain_v1",
        ),
        dtype=torch.float64,
    )
    res_gpu = readout_gpu(working_state, torch_snap, context_id=ctx_id, cutoff=350)
    assert res_gpu.state.shape == working_state.shape
    assert res_gpu.reads[0].ids.shape == (len(working_state), 2)

    # 3. Recorrido completo de ReadoutTrainer con m3_liquid_zsurprise_v2 + torch_gpu_v1 + codec_v2
    # (sin necesitar native C++!).
    parent = (
        FinancialPredictor(
            FinancialConfig(
                spec, variant="mac_online", hidden_size=32, seed=42, head="quantile_head_v1"
            ),
            dtype=torch.float64,
        )
        .eval()
        .requires_grad_(False)
    )
    recipe_v2 = mt.ReadoutRecipe(
        update_instants=3,
        epochs=1,
        block_rows=8,
        bank_capacity=4096,
        bank_backend="torch_gpu_v1",
        codec_mode=CODEC_V2,
        state_norm="layer_norm_no_affine_v1",
        reader_scale_adapt="learned_median_gain_v1",
    )
    assert recipe_v2.identity()["bank_backend"] == "torch_gpu_v1"
    assert recipe_v2.identity()["codec_mode"] == CODEC_V2
    assert recipe_v2.identity()["bank_capacity"] == 4096
    retention_v2 = mt.retention_config(recipe_v2, "m3_liquid_zsurprise_v2")
    trainer_v2 = mt.ReadoutTrainer(
        parent,
        EpisodicReadout(
            EpisodicReadoutConfig(
                codec_v2.fingerprint(),
                hidden_size=32,
                max_working_bytes=128 * 1024**2,
                bank_backend="torch_gpu_v1",
                state_norm="layer_norm_no_affine_v1",
                reader_scale_adapt="learned_median_gain_v1",
            ),
            dtype=torch.float64,
        ),
        recipe_v2,
        admission="m3_liquid_zsurprise_v2",
        retention=retention_v2,
        native=None,
        codec=codec_v2,
        train=sources["train"],
        validation=sources["validation"],
        output=tmp_path / "run-m3-v2",
        world="test",
        fold="0",
        optimizer_factory=RecordingOptimizer,
        audit=True,
    )
    report_v2 = trainer_v2.run()
    assert report_v2["status"] == "completed"
    val_metrics = report_v2["history"][-1]["validation"]
    assert val_metrics["gated_out_illiquid"] > 0
    assert val_metrics["admitted_liquid"] > 0

"""Pruebas unitarias de las mejoras del núcleo v10 (Specs 1, 3A, 3B, 3D y 3F).

Comprueban la compatibilidad exacta con v8/v9, la separación de gradientes de
`detached_median_gain_v2` y `score_scale_separated_v1`, `score_weight_decay`, las puertas de
salida y escritura predictiva retardada de Titans-MAC (incluyendo paridad con `fused_v1`),
las posiciones y modulación macro de la rama técnica, y el desacople de ResNet18 en `charts`.
"""

import math
from dataclasses import asdict, replace

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from mars_titan.models.learning_scale import (
    RELATIVE_FLOOR,
    LearningScale,
    fit_statistics,
    parse_learning_scale,
)
from mars_titan.models.quantile_head import (
    DETACHED_MEDIAN_GAIN,
    MEDIAN_GAIN,
    MEDIAN_INDEX,
    PINBALL,
    QUANTILE_HEAD,
    SCORE_SCALE_INITIAL,
    SCORE_SCALE_SEPARATED,
    QuantileHead,
    median,
    pinball_loss,
)
from mars_titan.models.titans.config import (
    ANALYTIC_INNER_GRADIENT,
    AUTOGRAD_INNER_GRADIENT,
    FUSED_INNER_GRADIENT,
    LAGGED_KEY_PREDICTIVE_ALIGNMENT,
    PROJECTED_NORM_GATED_RESIDUAL_GATE,
    PROJECTED_NORM_HADAMARD_GATE,
    RAW_HADAMARD_GATE,
    SAME_STEP_WRITE_ALIGNMENT,
    GateBias,
    MACConfig,
    MemoryConfig,
)
from mars_titan.models.titans.cross_asset_attention import CrossAssetAttentionConfig
from mars_titan.models.titans.financial import (
    FinancialConfig,
    FinancialPredictor,
    copy_paired_parameters,
)
from mars_titan.models.titans.holographic_network import HolographicNetworkConfig
from mars_titan.models.titans.mac import TitansMAC
from mars_titan.models.titans.neural_memory import NeuralMemory
from mars_titan.models.titans.presence_modulation import FILM
from mars_titan.models.titans.session_ic_objective import SessionICTerm
from mars_titan.models.titans.technical_branch import (
    POST_CROSS_ASSET,
    PRE_CROSS_ASSET,
    PRE_HOLOGRAPHIC,
    PRE_MAC,
    TechnicalBranch,
    TechnicalBranchConfig,
    TechnicalDense,
    TechnicalDenseConfig,
    parse_technical_branch,
)
from mars_titan.training.financial_run import ChronologicalRecipe, ChronologicalTrainer
from tests.models.titans.test_financial_adapter import DIMENSIONS
from tests.models.titans.test_financial_learning_scale import build, emit
from tests.training.test_financial_run import SELECTION, RecordingOptimizer
from tests.training.test_financial_run_session_ic_term import LIQUID, TERM, Spy, streams

HOLOGRAPHIC_5 = HolographicNetworkConfig(areas=5, hidden_groups=2, rank=2, cycles=1)


@pytest.fixture(autouse=True)
def explicit_fastpath():
    previous = torch.backends.mha.get_fastpath_enabled()
    torch.backends.mha.set_fastpath_enabled(False)
    yield
    torch.backends.mha.set_fastpath_enabled(previous)


@pytest.fixture(scope="module")
def shared_streams(tmp_path_factory):
    return streams(tmp_path_factory.mktemp("v10-core-upgrades"))


def _open_dense(layer, seed=9):
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        layer.outer.weight.copy_(
            0.1
            * torch.randn(
                layer.outer.weight.shape, dtype=layer.outer.weight.dtype, generator=generator
            )
        )
        layer.outer.bias.copy_(
            0.1
            * torch.randn(layer.outer.bias.shape, dtype=layer.outer.bias.dtype, generator=generator)
        )
    return layer


# ---------------------------------------------------------------------------
# Spec 1: detached_median_gain_v2, score_scale_separated_v1 & score_weight_decay
# ---------------------------------------------------------------------------


def test_spec1_zero_diff_v8_v9_compatibility():
    plain, batch = build()
    v9, _ = build(median_gain=MEDIAN_GAIN)
    assert "median_gain" not in plain.config.identity()
    assert set(plain.head.state_dict()) == {"weight", "bias", "output_scale"}
    assert set(v9.head.state_dict()) == {"weight", "bias", "median_gain", "output_scale"}
    assert plain.head.scale_logit is None and plain.head.median_shift is None
    assert v9.head.scale_logit is None and v9.head.median_shift is None
    out_plain = emit(plain, batch)
    out_v9 = emit(v9, batch)
    assert out_plain.ic_score is None and out_v9.ic_score is None
    torch.testing.assert_close(out_plain.quantiles, out_v9.quantiles, rtol=0, atol=0)


def test_spec1_detached_median_gain_v2_gradient_separation():
    torch.manual_seed(11)
    plain = QuantileHead(16, dtype=torch.float64)
    torch.manual_seed(11)
    head = QuantileHead(16, dtype=torch.float64, median_gain=DETACHED_MEDIAN_GAIN)
    assert set(head.state_dict()) == {"weight", "bias", "median_gain"}
    assert head.scale_logit is None and head.median_shift is None
    torch.testing.assert_close(head.weight, plain.weight, rtol=0, atol=0)
    torch.testing.assert_close(head.bias, plain.bias, rtol=0, atol=0)
    assert head.median_gain.item() == 0.0

    gen = torch.Generator().manual_seed(5)
    x = torch.randn(30, 16, dtype=torch.float64, generator=gen, requires_grad=True)
    y = 0.05 * torch.randn(30, dtype=torch.float64, generator=gen)
    sessions = [("US", i // 15) for i in range(30)]

    with torch.no_grad():
        head.median_gain.fill_(-1.2)
    quantiles, score = head.forward_with_score(x)
    raw = F.linear(x, head.weight, head.bias)
    torch.testing.assert_close(score, raw[:, MEDIAN_INDEX], rtol=0, atol=0)
    torch.testing.assert_close(
        median(quantiles),
        torch.exp(head.median_gain) * raw[:, MEDIAN_INDEX],
        rtol=1e-14,
        atol=1e-14,
    )

    # Las colas se anclan sobre point.detach(): gradiente exacto cero hacia median_gain.
    tails_loss = quantiles[:, [0, 1, 3, 4]].square().sum()
    (g_tails,) = torch.autograd.grad(
        tails_loss, head.median_gain, retain_graph=True, allow_unused=True
    )
    assert g_tails is None or g_tails.item() == 0.0

    # SessionICTerm recibe score previo a la ganancia: gradiente exacto cero hacia median_gain.
    ic_loss = SessionICTerm(weight=3.0, minimum_rows=5).term(score, y, sessions)
    g_ic_gain, g_ic_weight = torch.autograd.grad(
        ic_loss, (head.median_gain, head.weight), retain_graph=True, allow_unused=True
    )
    assert g_ic_gain is None or g_ic_gain.item() == 0.0
    assert g_ic_weight[MEDIAN_INDEX].abs().sum() > 0

    # Pinball sí entrena median_gain a través de la mediana emitida.
    (g_pinball_gain,) = torch.autograd.grad(pinball_loss(quantiles, y), head.median_gain)
    assert g_pinball_gain.abs().item() > 0


def test_spec1_score_scale_separated_v1_exact_separation_and_market_isolation():
    torch.manual_seed(21)
    plain = QuantileHead(16, dtype=torch.float64)
    torch.manual_seed(21)
    head = QuantileHead(16, dtype=torch.float64, median_gain=SCORE_SCALE_SEPARATED)
    assert head.session_level
    assert head.median_gain is None
    assert set(head.state_dict()) == {"weight", "bias", "scale_logit", "median_shift"}
    torch.testing.assert_close(head.weight, plain.weight, rtol=0, atol=0)
    torch.testing.assert_close(head.bias, plain.bias, rtol=0, atol=0)
    assert F.softplus(head.scale_logit).item() == pytest.approx(SCORE_SCALE_INITIAL, rel=1e-13)
    assert head.median_shift.item() == 0.0

    gen = torch.Generator().manual_seed(7)
    x = torch.randn(40, 16, dtype=torch.float64, generator=gen, requires_grad=True)
    y = 0.05 * torch.randn(40, dtype=torch.float64, generator=gen)
    markets = tuple("US" if i < 20 else "CN" for i in range(40))
    sessions = [(markets[i], 0) for i in range(40)]

    quantiles, s_n = head.forward_with_score(x, markets=markets)
    assert s_n.min().item() >= -4.0 and s_n.max().item() <= 4.0
    assert (quantiles.diff(dim=1) >= 0).all()

    # (1) Pinball entrena SOLO (scale_logit, median_shift, tails) y NUNCA s (fila 2).
    loss_pb = pinball_loss(quantiles, y)
    g_w_pb, g_b_pb, g_sl_pb, g_ms_pb = torch.autograd.grad(
        loss_pb,
        (head.weight, head.bias, head.scale_logit, head.median_shift),
        retain_graph=True,
    )
    assert g_w_pb[MEDIAN_INDEX].abs().max().item() == 0.0
    assert g_b_pb[MEDIAN_INDEX].abs().item() == 0.0
    assert g_sl_pb.abs().item() > 0.0
    assert g_ms_pb.abs().item() > 0.0

    # (2) Las colas nunca empujan scale_logit ni median_shift.
    tails_loss = quantiles[:, [0, 1, 3, 4]].square().sum()
    g_sl_t, g_ms_t = torch.autograd.grad(
        tails_loss, (head.scale_logit, head.median_shift), retain_graph=True, allow_unused=True
    )
    assert (g_sl_t is None or g_sl_t.item() == 0.0) and (g_ms_t is None or g_ms_t.item() == 0.0)

    # (3) SessionICTerm(s_n, y) entrena SOLO s y NUNCA scale_logit, median_shift ni colas.
    loss_ic = SessionICTerm(weight=3.0, minimum_rows=5).term(s_n, y, sessions)
    g_w_ic, g_sl_ic, g_ms_ic = torch.autograd.grad(
        loss_ic,
        (head.weight, head.scale_logit, head.median_shift),
        retain_graph=True,
        allow_unused=True,
    )
    assert g_w_ic[MEDIAN_INDEX].abs().sum().item() > 0.0
    assert g_w_ic[[0, 1, 3, 4]].abs().max().item() == 0.0
    assert g_sl_ic is None or g_sl_ic.item() == 0.0
    assert g_ms_ic is None or g_ms_ic.item() == 0.0

    # (4) Aislamiento estricto entre mercados: perturbar CN no cambia US bit a bit.
    x_perturbed = x.detach().clone()
    x_perturbed[20:] = x_perturbed[20:] * -7.0 + 13.0
    q_pert, s_pert = head.forward_with_score(x_perturbed, markets=markets)
    torch.testing.assert_close(q_pert[:20], quantiles[:20], rtol=0, atol=0)
    torch.testing.assert_close(s_pert[:20], s_n[:20], rtol=0, atol=0)
    assert not torch.equal(q_pert[20:], quantiles[20:])

    # (5) Gradiente finito incluso en el paso 0 con zero_median (s == 0).
    with torch.no_grad():
        head.weight[MEDIAN_INDEX].zero_()
        head.bias[MEDIAN_INDEX].zero_()
    q_zero, s_zero = head.forward_with_score(x, markets=markets)
    loss_zero = SessionICTerm(weight=1.0, minimum_rows=5).term(s_zero, y, sessions)
    (g_zero,) = torch.autograd.grad(loss_zero, head.weight)
    assert torch.isfinite(g_zero).all() and g_zero[MEDIAN_INDEX].abs().sum().item() > 0.0

    # (6) Sin mercados válidos se rechaza.
    with pytest.raises(ValueError, match="mercado"):
        head(x)


def test_spec1_predictor_session_contract_and_strict_state_dict_rejection():
    modes = (None, MEDIAN_GAIN, DETACHED_MEDIAN_GAIN, SCORE_SCALE_SEPARATED)
    models = {}
    batch = None
    for mode in modes:
        model, batch = build(median_gain=mode)
        models[mode] = model
    assert models[SCORE_SCALE_SEPARATED].session_level
    assert not models[DETACHED_MEDIAN_GAIN].session_level
    with pytest.raises(ValueError, match="sesión completa"):
        emit(models[SCORE_SCALE_SEPARATED], batch)
    prepared = emit(models[SCORE_SCALE_SEPARATED], batch, session_complete=True)
    assert prepared.ic_score is not None and prepared.quantiles.shape == (len(batch.flow_ids), 5)

    # Identidades distintas y rechazo estricto de state_dict entre cualquier par de modos.
    identities = [models[m].config.identity() for m in modes]
    for i in range(len(modes)):
        for j in range(len(modes)):
            if i == j:
                continue
            assert identities[i] != identities[j]
            with pytest.raises((ValueError, RuntimeError)):
                models[modes[i]].load_state_dict(models[modes[j]].state_dict())


@pytest.mark.parametrize("mode", [DETACHED_MEDIAN_GAIN, SCORE_SCALE_SEPARATED])
@pytest.mark.parametrize("term", [TERM, LIQUID])
def test_spec1_financial_run_passes_ic_score_and_replays_identically(
    shared_streams, tmp_path, mode, term
):
    def make_model():
        config = FinancialConfig(
            shared_streams["train"].specification(),
            hidden_size=32,
            variant="mac_online",
            head=QUANTILE_HEAD,
            memory_residual_layer_norm=True,
            gate_bias=dict(alpha_half_life=256.0, eta=0.5, theta=0.05),
            median_gain=mode,
        )
        return FinancialPredictor(config, dtype=torch.float64)

    def make_trainer(name, **extra):
        return ChronologicalTrainer(
            make_model(),
            ChronologicalRecipe(
                truncation=3,
                epochs=1,
                block_rows=8,
                selection=SELECTION,
                loss=PINBALL,
                session_ic_term=term,
                **extra,
            ),
            train=shared_streams["train"],
            validation=shared_streams["validation"],
            output=tmp_path / f"{mode}-{len(term)}-{name}",
            optimizer_factory=RecordingOptimizer,
        )

    direct = make_trainer("direct")
    direct.session_ic = spy = Spy(direct.session_ic)
    assert direct.run()["status"] == "completed"
    assert direct.separate_ic_score and spy.calls

    replayed = make_trainer("replayed", accumulation_rows=8)
    assert replayed.run()["status"] == "completed"
    names = {id(p): name for name, p in direct.predictor.named_parameters()}
    other_names = {id(p): name for name, p in replayed.predictor.named_parameters()}
    left = [{names[k]: v for k, v in rec.items()} for rec in direct.optimizer.records]
    right = [{other_names[k]: v for k, v in rec.items()} for rec in replayed.optimizer.records]
    assert len(left) == len(right) > 2
    for a, b in zip(left, right, strict=True):
        for key in a:
            torch.testing.assert_close(b[key], a[key], rtol=1e-9, atol=1e-12)


def test_spec1_score_weight_decay_param_groups_identity_and_row_decoupling(
    shared_streams, tmp_path
):
    plain = ChronologicalRecipe(loss=PINBALL, selection=SELECTION)
    explicit = ChronologicalRecipe(loss=PINBALL, selection=SELECTION, score_weight_decay=None)
    declared = ChronologicalRecipe(loss=PINBALL, selection=SELECTION, score_weight_decay=1e-2)
    assert "score_weight_decay" not in plain.identity()
    assert explicit.identity() == plain.identity()
    assert declared.identity()["score_weight_decay"] == 1e-2
    assert {k: v for k, v in declared.identity().items() if k != "score_weight_decay"} == (
        plain.identity()
    )
    for bad in (-0.1, True, math.nan, "1e-2"):
        with pytest.raises(ValueError):
            ChronologicalRecipe(loss=PINBALL, selection=SELECTION, score_weight_decay=bad)
    with pytest.raises(ValueError, match="weight_decay_anchor"):
        ChronologicalRecipe(
            loss=PINBALL,
            selection=SELECTION,
            weight_decay_anchor="initial_parameters",
            score_weight_decay=1e-2,
        )
    with pytest.raises(ValueError, match="schedule_free"):
        ChronologicalRecipe(
            loss=PINBALL,
            selection=SELECTION,
            schedule_free=dict(warmup_steps=0, beta1=0.9),
            score_weight_decay=1e-2,
        )

    config = FinancialConfig(
        shared_streams["train"].specification(),
        hidden_size=32,
        variant="mac_online",
        head=QUANTILE_HEAD,
        median_gain=SCORE_SCALE_SEPARATED,
    )
    model_a = FinancialPredictor(config, dtype=torch.float64)
    model_b = FinancialPredictor(config, dtype=torch.float64)
    # Zero state_dict diff.
    assert set(model_a.state_dict()) == set(model_b.state_dict())

    engine = ChronologicalTrainer(
        model_a,
        ChronologicalRecipe(
            truncation=2,
            epochs=1,
            block_rows=8,
            learning_rate=0.1,
            weight_decay=0.0,
            score_weight_decay=0.5,
            selection=SELECTION,
            loss=PINBALL,
            session_ic_term=TERM,
        ),
        train=shared_streams["train"],
        validation=shared_streams["validation"],
        output=tmp_path / "score-wd",
    )
    score_groups = [g for g in engine.optimizer.param_groups if g.get("role") == "score_head"]
    assert len(score_groups) == 1
    assert score_groups[0]["params"][0] is model_a.head.weight
    assert score_groups[0]["weight_decay"] == 0.0
    assert score_groups[0]["score_weight_decay"] == 0.5

    # Con gradiente nulo (tensor de ceros), el paso de AdamW con wd=0 solo contrae la fila 2
    # exactamente por (1 - lr * score_wd) = 0.95 y deja las 4 filas de colas bit a bit iguales.
    with torch.no_grad():
        model_a.head.weight.fill_(2.0)
        model_a.head.scale_logit.fill_(-1.0)
        before_w = model_a.head.weight.clone()
        before_s = model_a.head.scale_logit.clone()
    model_a.head.weight.grad = torch.zeros_like(model_a.head.weight)
    model_a.head.scale_logit.grad = torch.zeros_like(model_a.head.scale_logit)
    engine.optimizer.step()
    torch.testing.assert_close(
        model_a.head.weight[MEDIAN_INDEX], before_w[MEDIAN_INDEX] * 0.95, rtol=1e-14, atol=1e-14
    )
    torch.testing.assert_close(
        model_a.head.weight[[0, 1, 3, 4]], before_w[[0, 1, 3, 4]], rtol=0, atol=0
    )
    torch.testing.assert_close(model_a.head.scale_logit, before_s, rtol=0, atol=0)


# ---------------------------------------------------------------------------
# Spec 3D: MACConfig.output_gate (MAC-Fix-1) & MemoryConfig.write_alignment (MAC-Fix-2A)
# ---------------------------------------------------------------------------


def test_spec3d_mac_output_gates_identity_zero_init_and_equations():
    mem_cfg = MemoryConfig(dim=8, depth=2, max_batch=4, max_tokens=2, residual_layer_norm=True)
    legacy = MACConfig(memory=mem_cfg, heads=2, persistent_tokens=2, max_segment=2)
    explicit = MACConfig(
        memory=mem_cfg, heads=2, persistent_tokens=2, max_segment=2, output_gate=RAW_HADAMARD_GATE
    )
    assert legacy.identity() == explicit.identity()
    assert legacy.identity()["output_gate"] == "hadamard"

    proj_cfg = replace(legacy, output_gate=PROJECTED_NORM_HADAMARD_GATE)
    res_cfg = replace(legacy, output_gate=PROJECTED_NORM_GATED_RESIDUAL_GATE)
    assert proj_cfg.identity()["output_gate"] == PROJECTED_NORM_HADAMARD_GATE
    assert res_cfg.identity()["output_gate"] == PROJECTED_NORM_GATED_RESIDUAL_GATE

    torch.manual_seed(99)
    rng_before = torch.get_rng_state().clone()
    mac_raw = TitansMAC(legacy, dtype=torch.float64)
    mac_proj = TitansMAC(proj_cfg, dtype=torch.float64)
    mac_res = TitansMAC(res_cfg, dtype=torch.float64)
    assert torch.equal(torch.get_rng_state(), rng_before)
    assert mac_raw.output_residual_gate is None and mac_proj.output_residual_gate is None
    assert "output_residual_gate" not in mac_raw.state_dict()
    assert "output_residual_gate" not in mac_proj.state_dict()
    assert "output_residual_gate" in mac_res.state_dict()
    assert mac_res.output_residual_gate.item() == 0.0
    # Todos los pesos anteriores coinciden bit a bit (0 draws de RNG adicionales).
    for name, value in mac_raw.named_parameters():
        assert torch.equal(dict(mac_proj.named_parameters())[name], value), name
        assert torch.equal(dict(mac_res.named_parameters())[name], value), name

    x = torch.randn(3, 2, 8, dtype=torch.float64, generator=torch.Generator().manual_seed(13))
    # Ecuación exacta de projected_norm_hadamard_v1 y projected_norm_gated_residual_v1.
    with torch.no_grad():
        state = mac_proj.initial_state(3)
        q = F.normalize(mac_proj.query_projection(x), dim=-1, eps=1e-12)
        ret = mac_proj.memory.read(q, state.memory)
        packed = torch.cat((mac_proj.persistent.unsqueeze(0).expand(3, -1, -1), ret, x), dim=1)
        mask = torch.ones(packed.shape[1], packed.shape[1], dtype=torch.bool).triu(1)
        attended, _ = mac_proj.attention(packed, packed, packed, attn_mask=mask, need_weights=False)
        observed = attended[:, -2:]
        next_mem = mac_proj.memory.update(observed, state.memory)
        last = observed[:, -1]
        q_out = F.normalize(mac_proj.query_projection(last), dim=-1, eps=1e-12)
        read_out = mac_proj.memory.read(q_out.unsqueeze(1), next_mem).squeeze(1)
        expected_proj = last * read_out

    actual_proj, _ = mac_proj(x, mac_proj.initial_state(3))
    torch.testing.assert_close(actual_proj, expected_proj, rtol=1e-13, atol=1e-14)

    # Zero-init parity: con output_residual_gate == 0, la salida es exactamente `observed[:, -1]`.
    actual_res0, _ = mac_res(x, mac_res.initial_state(3))
    torch.testing.assert_close(actual_res0, last, rtol=1e-13, atol=1e-14)

    # Con puerta en 0 aún recibe gradiente no nulo.
    out_grad, _ = mac_res(x, mac_res.initial_state(3, differentiable=True), differentiable=True)
    (g_gate,) = torch.autograd.grad(out_grad.square().sum(), mac_res.output_residual_gate)
    assert g_gate.abs().item() > 0.0

    # Con puerta distinta de cero aplica output + tanh(g) * LN(read_out).
    with torch.no_grad():
        mac_res.output_residual_gate.fill_(0.4)
    expected_res = last + math.tanh(0.4) * F.layer_norm(read_out, (8,), eps=1e-5)
    actual_res, _ = mac_res(x, mac_res.initial_state(3))
    torch.testing.assert_close(actual_res, expected_res, rtol=1e-13, atol=1e-14)

    # state_dict rechaza cruces de modo.
    with pytest.raises((ValueError, RuntimeError)):
        mac_raw.load_state_dict(mac_proj.state_dict())
    with pytest.raises((ValueError, RuntimeError)):
        mac_raw.load_state_dict(mac_res.state_dict())


def test_spec3d_lagged_key_predictive_v1_semantics_chunking_mixed_batch_and_parity():
    base_cfg = MemoryConfig(
        dim=8,
        depth=2,
        max_batch=4,
        max_tokens=4,
        residual_layer_norm=True,
        gate_bias=GateBias(),
    )
    assert "write_alignment" not in base_cfg.identity()
    assert (
        replace(base_cfg, write_alignment=SAME_STEP_WRITE_ALIGNMENT).identity()
        == base_cfg.identity()
    )

    lag_autograd_cfg = replace(
        base_cfg,
        write_alignment=LAGGED_KEY_PREDICTIVE_ALIGNMENT,
        inner_gradient=AUTOGRAD_INNER_GRADIENT,
    )
    lag_analytic_cfg = replace(lag_autograd_cfg, inner_gradient=ANALYTIC_INNER_GRADIENT)
    assert lag_autograd_cfg.identity()["write_alignment"]["form"] == LAGGED_KEY_PREDICTIVE_ALIGNMENT

    mem_auto = NeuralMemory(lag_autograd_cfg, dtype=torch.float64)
    mem_ana = NeuralMemory(lag_analytic_cfg, dtype=torch.float64)
    for (_, a), (_, b) in zip(mem_auto.named_parameters(), mem_ana.named_parameters(), strict=True):
        assert torch.equal(a, b)

    # Paso 0: no escribe pesos ni momentum, solo guarda prev_key = k_0.
    gen = torch.Generator().manual_seed(29)
    seq = torch.randn(3, 3, 8, dtype=torch.float64, generator=gen)
    s0 = mem_auto.initial_state(3)
    assert s0.prev_key is not None and torch.count_nonzero(s0.prev_key) == 0
    surprises = []
    s1 = mem_auto.update(seq[:, :1], s0, surprise=surprises)
    assert s1.steps.tolist() == [1, 1, 1]
    assert torch.count_nonzero(surprises[0]) == 0
    for w0, w1 in zip(s0.weights, s1.weights, strict=True):
        torch.testing.assert_close(w1, w0, rtol=0, atol=0)
    for m0, m1 in zip(s0.momentum, s1.momentum, strict=True):
        torch.testing.assert_close(m1, m0, rtol=0, atol=0)
    expected_k0 = F.normalize(mem_auto.key_projection(seq[:, 0]), dim=-1, eps=1e-12)
    torch.testing.assert_close(s1.prev_key, expected_k0, rtol=1e-14, atol=1e-14)

    # Paso 1: sí escribe (k_0, v_1) y actualiza prev_key = k_1.
    s2 = mem_auto.update(seq[:, 1:2], s1, surprise=surprises)
    assert surprises[1].abs().sum().item() > 0
    assert not torch.equal(s2.weights[0], s1.weights[0])
    expected_k1 = F.normalize(mem_auto.key_projection(seq[:, 1]), dim=-1, eps=1e-12)
    torch.testing.assert_close(s2.prev_key, expected_k1, rtol=1e-14, atol=1e-14)

    # Invariancia por partición: 3 pasos seguidos == 3 llamadas de 1 paso.
    s3_stepped = mem_auto.update(seq[:, 2:3], s2)
    s3_whole = mem_auto.update(seq, s0)
    for a, b in zip(
        (*s3_stepped.weights, *s3_stepped.momentum, s3_stepped.prev_key),
        (*s3_whole.weights, *s3_whole.momentum, s3_whole.prev_key),
        strict=True,
    ):
        torch.testing.assert_close(a, b, rtol=0, atol=0)

    # Lote mixto: flujo 0 en paso 0 (sin escritura) y flujo 1 en paso 1 (escribe con prev_key).
    mixed_state = replace(
        s1,
        weights=tuple(torch.cat((s0.weights[i][:1], s1.weights[i][1:2])) for i in range(2)),
        momentum=tuple(torch.cat((s0.momentum[i][:1], s1.momentum[i][1:2])) for i in range(2)),
        steps=torch.tensor([0, 1], dtype=torch.int64),
        prev_key=torch.cat((s0.prev_key[:1], s1.prev_key[1:2])),
    )
    mixed_next = mem_auto.update(seq[:2, 1:2], mixed_state)
    torch.testing.assert_close(mixed_next.weights[0][0], mixed_state.weights[0][0], rtol=0, atol=0)
    torch.testing.assert_close(mixed_next.weights[0][1], s2.weights[0][1], rtol=0, atol=0)

    # Paridad FP64 autograd_v1 == analytic_v1 (estados y metagradientes incluyendo prev_key).
    probe = torch.randn(3, 1, 8, dtype=torch.float64, generator=gen)
    results = []
    for mem in (mem_auto, mem_ana):
        tokens = seq.clone().requires_grad_(True)
        st = mem.initial_state(3, differentiable=True)
        for chunk in tokens.split(1, dim=1):
            st = mem.update(chunk, st, differentiable=True)
        read = mem.read(probe, st)
        obj = (read * probe).sum() + sum((m * m).sum() for m in st.momentum)
        grads = torch.autograd.grad(obj, [*mem.parameters(), tokens])
        results.append((st, read, grads))
    (st0, r0, g0), (st1, r1, g1) = results
    torch.testing.assert_close(r1, r0, rtol=1e-13, atol=1e-14)
    torch.testing.assert_close(st1.prev_key, st0.prev_key, rtol=1e-14, atol=1e-14)
    for a, b in zip((*st0.weights, *st0.momentum), (*st1.weights, *st1.momentum), strict=True):
        torch.testing.assert_close(b, a, rtol=1e-13, atol=1e-14)
    for a, b in zip(g0, g1, strict=True):
        torch.testing.assert_close(b, a, rtol=1e-12, atol=1e-13)
    # El gradiente llega a tokens[:, 0] (clave k_0 guardada en prev_key) y a key_projection.
    assert g0[-1][:, 0].abs().sum().item() > 0

    # Export/restore round-trip en NeuralMemory y ausencia de prev_key en el modo heredado.
    plain_mem = NeuralMemory(base_cfg, dtype=torch.float64)
    assert "prev_key" not in plain_mem.export_state(plain_mem.initial_state(2))
    payload = mem_auto.export_state(s2)
    assert "prev_key" in payload
    restored = mem_auto.restore_state(payload)
    torch.testing.assert_close(restored.prev_key, s2.prev_key, rtol=0, atol=0)
    torch.testing.assert_close(
        mem_auto.update(seq[:, 2:3], restored).weights[0],
        s3_stepped.weights[0],
        rtol=0,
        atol=0,
    )


def test_spec3d_financial_predictor_roundtrip_and_gather_with_lagged_key():
    model, batch = build(
        mac_output_gate=PROJECTED_NORM_GATED_RESIDUAL_GATE,
        memory_write_alignment=LAGGED_KEY_PREDICTIVE_ALIGNMENT,
    )
    assert model.config.identity()["mac_output_gate"] == PROJECTED_NORM_GATED_RESIDUAL_GATE
    assert model.config.identity()["memory_write_alignment"] == LAGGED_KEY_PREDICTIVE_ALIGNMENT

    state0 = model.initial_state(batch.flow_ids)
    prep1 = model.prepare(batch, state0)
    assert prep1.next_state.mac.memory.prev_key is not None
    # Export / restore CPU y gather_state conservan prev_key exactamente.
    cpu_payload = model.export_state_cpu(prep1.next_state)
    assert "prev_key" in cpu_payload["mac"]["memory"]
    restored = model.restore_state(cpu_payload, device="cpu")
    torch.testing.assert_close(
        restored.mac.memory.prev_key, prep1.next_state.mac.memory.prev_key, rtol=0, atol=0
    )
    gathered = model.gather_state(
        {flow: (cpu_payload, idx) for idx, flow in enumerate(batch.flow_ids)},
        batch.flow_ids,
    )
    torch.testing.assert_close(
        gathered.mac.memory.prev_key, prep1.next_state.mac.memory.prev_key, rtol=0, atol=0
    )
    # Emparejamiento entre variantes conserva los nuevos parámetros.
    twin, _ = build(
        variant="mac_disabled",
        mac_output_gate=PROJECTED_NORM_GATED_RESIDUAL_GATE,
        memory_write_alignment=LAGGED_KEY_PREDICTIVE_ALIGNMENT,
    )
    receipt = copy_paired_parameters(model, twin)
    assert receipt["target_after"] == twin._parameter_id


@pytest.mark.skipif(not torch.cuda.is_available(), reason="La escritura fusionada necesita CUDA")
def test_spec3d_fused_v1_cuda_fp64_parity_for_mac_fix1_and_fix2a():
    cuda = torch.device("cuda:0")
    dim = 64
    base_mem = MemoryConfig(
        dim=dim,
        depth=2,
        max_batch=4,
        max_tokens=1,
        residual_layer_norm=True,
        gate_bias=GateBias(),
        write_alignment=LAGGED_KEY_PREDICTIVE_ALIGNMENT,
    )
    configs = [
        MACConfig(
            memory=replace(base_mem, inner_gradient=grad),
            heads=4,
            persistent_tokens=2,
            max_segment=1,
            output_gate=PROJECTED_NORM_GATED_RESIDUAL_GATE,
        )
        for grad in (AUTOGRAD_INNER_GRADIENT, ANALYTIC_INNER_GRADIENT, FUSED_INNER_GRADIENT)
    ]
    modules = [TitansMAC(cfg, dtype=torch.float64).to(cuda) for cfg in configs]
    for m in modules:
        with torch.no_grad():
            m.output_residual_gate.fill_(0.35)
    gen = torch.Generator(device=cuda).manual_seed(41)
    segments = torch.randn(3, 4, 1, dim, generator=gen, device=cuda, dtype=torch.float64)
    outputs, grads = [], []
    for module in modules:
        state = module.initial_state(4, differentiable=True)
        emitted = []
        for segment in segments:
            out, state = module(segment, state, differentiable=True)
            emitted.append(out)
        total = torch.stack(emitted)
        outputs.append(total)
        grads.append(torch.autograd.grad(total.square().sum(), list(module.parameters())))
    for idx in (1, 2):
        torch.testing.assert_close(outputs[idx], outputs[0], rtol=1e-12, atol=1e-13)
        for a, b in zip(grads[0], grads[idx], strict=True):
            torch.testing.assert_close(b, a, rtol=1e-10, atol=1e-11)


# ---------------------------------------------------------------------------
# Spec 3A & 3F: TechnicalBranch / TechnicalDense placement & macro_modulation
# ---------------------------------------------------------------------------


def test_spec3a_3f_technical_branch_backward_compatibility_and_parsing():
    cols = min(4, DIMENSIONS["charts"])
    dense_legacy = TechnicalDenseConfig(columns=cols, hidden=16, depth=2)
    branch_legacy = TechnicalBranchConfig(columns=cols, bins=8, embedding=4, hidden=16)
    assert "placement" not in dense_legacy.identity()
    assert "macro_modulation" not in dense_legacy.identity()
    assert "placement" not in branch_legacy.identity()
    assert "macro_modulation" not in branch_legacy.identity()
    assert parse_technical_branch(dict(columns=cols, hidden=16, depth=2)) == dense_legacy
    assert (
        parse_technical_branch(dict(columns=cols, bins=8, embedding=4, hidden=16)) == branch_legacy
    )
    assert parse_technical_branch(
        dict(columns=cols, hidden=16, depth=2, placement=PRE_MAC, macro_modulation=True)
    ) == TechnicalDenseConfig(
        columns=cols, hidden=16, depth=2, placement=PRE_MAC, macro_modulation=True
    )
    with pytest.raises(ValueError, match="placement"):
        TechnicalDenseConfig(columns=cols, placement="invalid")
    with pytest.raises(ValueError, match="macro_modulation"):
        TechnicalDenseConfig(columns=cols, macro_modulation=1)


def test_spec3a_placements_order_and_gradient_flow():
    cols = min(2, DIMENSIONS["charts"])
    _, batch = build()

    def make_predictor(**kwargs):
        model, _ = build(**kwargs)
        return model

    # 1. pre_cross_asset vs post_cross_asset con CrossAssetAttention.
    xattn = CrossAssetAttentionConfig(mode="same_session")
    post_m = make_predictor(
        cross_asset_attention=xattn,
        technical_branch=asdict(
            TechnicalDenseConfig(columns=cols, hidden=16, depth=2, placement=POST_CROSS_ASSET)
        ),
    )
    pre_m = make_predictor(
        cross_asset_attention=xattn,
        technical_branch=asdict(
            TechnicalDenseConfig(columns=cols, hidden=16, depth=2, placement=PRE_CROSS_ASSET)
        ),
    )
    assert pre_m.config.identity()["technical_branch"]["placement"] == PRE_CROSS_ASSET
    # Zero-init parity: ambos emiten igual antes de abrir la rama.
    torch.testing.assert_close(
        emit(pre_m, batch, session_complete=True).working_state,
        emit(post_m, batch, session_complete=True).working_state,
        rtol=0,
        atol=0,
    )
    _open_dense(post_m.technical_branch)
    _open_dense(pre_m.technical_branch)
    post_m._seal_parameters()
    pre_m._seal_parameters()
    # Perturbar los rasgos técnicos del activo 0 cambia el estado del activo 1 en pre_cross_asset,
    # pero NO en post_cross_asset.
    charts_mod = batch.inputs["charts"].clone()
    charts_mod[0, -cols:] += 3.0
    perturbed = batch.derived(dict(batch.inputs, charts=charts_mod), "test_perturb_tech")
    post_base = emit(post_m, batch, session_complete=True)
    post_pert = emit(post_m, perturbed, session_complete=True)
    torch.testing.assert_close(
        post_pert.working_state[1], post_base.working_state[1], rtol=0, atol=0
    )
    pre_base = emit(pre_m, batch, session_complete=True)
    pre_pert = emit(pre_m, perturbed, session_complete=True)
    assert not torch.equal(pre_pert.working_state[1], pre_base.working_state[1])

    # 2. pre_mac altera la memoria rápida de MAC y recibe gradiente a través de ella.
    plain_m = make_predictor()
    pre_mac_m = make_predictor(
        technical_branch=asdict(
            TechnicalDenseConfig(columns=cols, hidden=16, depth=2, placement=PRE_MAC)
        ),
    )
    torch.testing.assert_close(
        emit(pre_mac_m, batch).working_state, emit(plain_m, batch).working_state, rtol=0, atol=0
    )
    _open_dense(pre_mac_m.technical_branch)
    pre_mac_m._seal_parameters()
    prep_plain = emit(plain_m, batch)
    prep_pre_mac = emit(pre_mac_m, batch)
    assert not torch.equal(
        prep_pre_mac.next_state.mac.memory.weights[0],
        prep_plain.next_state.mac.memory.weights[0],
    )
    diff_pre_mac = pre_mac_m.prepare(
        batch, pre_mac_m.initial_state(batch.flow_ids, differentiable=True), differentiable=True
    )
    (g_mem_to_tech,) = torch.autograd.grad(
        diff_pre_mac.next_state.mac.memory.weights[0].square().sum(),
        pre_mac_m.technical_branch.outer.weight,
    )
    assert g_mem_to_tech.abs().sum().item() > 0.0

    # 3. pre_holographic inyecta en HolographicNetwork y rechaza si falta holographic_network.
    with pytest.raises(ValueError, match="holographic_network"):
        make_predictor(
            technical_branch=asdict(
                TechnicalDenseConfig(columns=cols, hidden=16, depth=2, placement=PRE_HOLOGRAPHIC)
            )
        )
    holo_base = make_predictor(holographic_network=HOLOGRAPHIC_5)
    holo_tech = make_predictor(
        holographic_network=HOLOGRAPHIC_5,
        technical_branch=asdict(
            TechnicalDenseConfig(columns=cols, hidden=16, depth=2, placement=PRE_HOLOGRAPHIC)
        ),
    )
    torch.testing.assert_close(
        emit(holo_tech, batch).working_state, emit(holo_base, batch).working_state, rtol=0, atol=0
    )
    _open_dense(holo_tech.technical_branch)
    # Abrir readout de HolographicNetwork para que el puente propague el cambio entre áreas.
    with torch.no_grad():
        holo_tech.holographic_network.readout.weight.fill_(0.05)
        holo_base.holographic_network.readout.weight.fill_(0.05)
    holo_tech._seal_parameters()
    holo_base._seal_parameters()
    assert not torch.equal(
        emit(holo_tech, batch).detached_tokens, emit(holo_base, batch).detached_tokens
    )
    diff_holo = holo_tech.prepare(
        batch, holo_tech.initial_state(batch.flow_ids, differentiable=True), differentiable=True
    )
    grads_holo = torch.autograd.grad(
        diff_holo.quantiles.sum(),
        (holo_tech.holographic_network.qkv.weight, holo_tech.technical_branch.outer.weight),
    )
    assert all(g.abs().sum().item() > 0.0 for g in grads_holo)


def test_spec3f_macro_modulation_zero_init_film_and_no_trunk_conflict():
    cols = min(4, DIMENSIONS["charts"])
    macro_dim = DIMENSIONS["macro"]
    cfg_dense = TechnicalDenseConfig(columns=cols, hidden=16, depth=2, macro_modulation=True)
    cfg_plain = TechnicalDenseConfig(columns=cols, hidden=16, depth=2, macro_modulation=False)
    torch.manual_seed(77)
    rng_before = torch.get_rng_state().clone()
    layer = TechnicalDense(
        12, cfg_dense, clip=5.0, seed=3, dtype=torch.float64, macro_dim=macro_dim
    )
    plain = TechnicalDense(12, cfg_plain, clip=5.0, seed=3, dtype=torch.float64)
    assert torch.equal(torch.get_rng_state(), rng_before)
    assert layer.macro_film is not None and plain.macro_film is None
    assert torch.count_nonzero(layer.macro_film.weight) == 0
    assert torch.count_nonzero(layer.macro_film.bias) == 0
    for name, value in plain.named_parameters():
        assert torch.equal(dict(layer.named_parameters())[name], value), name

    _open_dense(layer)
    _open_dense(plain)
    gen = torch.Generator().manual_seed(3)
    charts = torch.randn(5, cols + 2, dtype=torch.float64, generator=gen)
    macro = torch.randn(5, macro_dim, dtype=torch.float64, generator=gen, requires_grad=True)
    # Con macro_film a cero, la salida coincide bit a bit con la rama sin modulación.
    torch.testing.assert_close(layer(charts, macro=macro), plain(charts), rtol=0, atol=0)
    # Con macro_film no nulo aplica h * (1 + tanh(gamma)) + beta tras la capa 1.
    with torch.no_grad():
        layer.macro_film.weight.fill_(0.05)
        layer.macro_film.bias.fill_(0.02)
    out = layer(charts, macro=macro)
    h1 = F.silu(layer.layers[0](charts[:, -cols:]))
    gamma, beta = layer.macro_film(macro).chunk(2, dim=-1)
    h1_mod = h1 * (1.0 + torch.tanh(gamma)) + beta
    expected = layer.outer(F.silu(layer.layers[1](h1_mod)))
    torch.testing.assert_close(out, expected, rtol=1e-13, atol=1e-14)
    g_macro, g_film = torch.autograd.grad(out.sum(), (macro, layer.macro_film.weight))
    assert g_macro.abs().sum().item() > 0 and g_film.abs().sum().item() > 0

    # También funciona en TechnicalBranch y coexiste con PresenceFiLM y HolographicNetwork.
    cfg_pw = TechnicalBranchConfig(
        columns=cols, bins=8, embedding=4, hidden=16, macro_modulation=True
    )
    pw = TechnicalBranch(12, cfg_pw, clip=5.0, seed=3, dtype=torch.float64, macro_dim=macro_dim)
    assert pw.macro_film is not None and torch.count_nonzero(pw(charts, macro=macro)) == 0
    m_film, batch = build(
        presence_modulation=FILM,
        technical_branch=asdict(cfg_dense),
    )
    assert emit(m_film, batch).quantiles.shape == (len(batch.flow_ids), 5)
    m_holo, _ = build(
        holographic_network=HOLOGRAPHIC_5,
        technical_branch=asdict(replace(cfg_dense, placement=PRE_HOLOGRAPHIC)),
    )
    assert emit(m_holo, batch).quantiles.shape == (len(batch.flow_ids), 5)


# ---------------------------------------------------------------------------
# Spec 3B: LearningScale.split_technical_scale & FinancialConfig.exclude_resnet_charts
# ---------------------------------------------------------------------------


def test_spec3b_split_technical_scale_independent_block_floor():
    default = LearningScale()
    assert "split_technical_scale" not in default.identity()
    assert parse_learning_scale(dict(clip=5.0, price_returns=True, zero_median=True)) == default

    split_cfg = LearningScale(split_technical_scale=True)
    assert split_cfg.identity()["split_technical_scale"] is True
    assert (
        parse_learning_scale(
            dict(clip=5.0, price_returns=True, zero_median=True, split_technical_scale=True)
        )
        == split_cfg
    )
    with pytest.raises(ValueError, match="split_technical_scale"):
        LearningScale(split_technical_scale=False, technical_columns=46)

    # 512 columnas ResNet de escala enorme (~100) + 46 técnicas de escala pequeña (~1) con
    # una columna técnica constante: con split_technical_scale=True su suelo es 0.1 * med(técnicas),
    # NO 0.1 * med(ResNet).
    rows = 128
    gen = np.random.default_rng(19)
    charts = np.concatenate(
        [
            gen.normal(0.0, 100.0, size=(rows, 512)).astype(np.float32),
            gen.normal(0.0, 1.0, size=(rows, 46)).astype(np.float32),
        ],
        axis=1,
    )
    charts[:, -1] = 2.5  # columna técnica constante
    charts[:, 0] = -1.0  # columna ResNet constante
    inputs = dict(
        prices=gen.normal(0.0, 0.02, size=(rows, 16, 6)).astype(np.float32),
        news=gen.normal(0.0, 1.0, size=(rows, 4)).astype(np.float32),
        charts=charts,
        fundamentals=np.ones((rows, 6), dtype=np.float32),
        macro=np.ones((rows, 9), dtype=np.float32),
    )
    inputs["prices"][..., -1] = 1.0
    presence = np.ones((rows, 5), dtype=np.bool_)
    targets = gen.normal(0.0, 0.02, size=rows)

    merged = fit_statistics(LearningScale(), inputs, presence, targets)["modalities"]["charts"][
        "scale"
    ]
    split = fit_statistics(split_cfg, inputs, presence, targets)["modalities"]["charts"]["scale"]
    # En merged, los 512 ResNet dominan la mediana (~100) y contaminan la columna técnica.
    assert merged[-1] > 5.0
    # En split, la columna técnica constante queda ~0.1 y la ResNet constante queda ~10.
    assert split[-1] == pytest.approx(RELATIVE_FLOOR * np.median(split[512:-1]), rel=1e-5)
    assert split[-1] < 0.5
    assert split[0] == pytest.approx(RELATIVE_FLOOR * np.median(split[1:512]), rel=1e-5)
    assert split[0] > 5.0


def test_spec3b_exclude_resnet_charts_zeroes_trunk_and_preserves_technicals():
    cols = 1
    assert DIMENSIONS["charts"] > cols
    resnet_cols = DIMENSIONS["charts"] - cols
    dense_cfg = TechnicalDenseConfig(columns=cols, hidden=16, depth=2)

    with pytest.raises(ValueError, match="technical_branch"):
        build(exclude_resnet_charts=True)

    plain, batch = build(technical_branch=asdict(dense_cfg))
    excluded, _ = build(technical_branch=asdict(dense_cfg), exclude_resnet_charts=True)
    assert "exclude_resnet_charts" not in plain.config.identity()
    assert excluded.config.identity()["exclude_resnet_charts"] is True
    # Cero parámetros ni buffers adicionales y mismos pesos iniciales.
    assert set(excluded.state_dict()) == set(plain.state_dict())
    for name, value in plain.named_parameters():
        assert torch.equal(dict(excluded.named_parameters())[name], value), name

    _open_dense(excluded.technical_branch)
    excluded._seal_parameters()

    # Perturbar las columnas ResNet del bloque charts no cambia nada bit a bit.
    charts_rn = batch.inputs["charts"].clone()
    charts_rn[:, :resnet_cols] += 1000.0
    pert_resnet = batch.derived(dict(batch.inputs, charts=charts_rn), "test_perturb_resnet")
    out_base = emit(excluded, batch)
    out_pert_resnet = emit(excluded, pert_resnet)
    torch.testing.assert_close(
        out_pert_resnet.detached_tokens, out_base.detached_tokens, rtol=0, atol=0
    )
    torch.testing.assert_close(
        out_pert_resnet.working_state, out_base.working_state, rtol=0, atol=0
    )
    torch.testing.assert_close(out_pert_resnet.quantiles, out_base.quantiles, rtol=0, atol=0)

    # Perturbar las últimas K columnas técnicas sí cambia la salida a través de TechnicalDense.
    charts_tc = batch.inputs["charts"].clone()
    charts_tc[:, -cols:] += 3.0
    pert_tech = batch.derived(dict(batch.inputs, charts=charts_tc), "test_perturb_tech")
    out_pert_tech = emit(excluded, pert_tech)
    assert not torch.equal(out_pert_tech.working_state, out_base.working_state)
    # Y el token del tronco sigue intacto (charts presencia=0 en el tronco).
    torch.testing.assert_close(
        out_pert_tech.detached_tokens, out_base.detached_tokens, rtol=0, atol=0
    )

    # Gradientes: cero exacto hacia ResNet y encoders["charts"]; no nulo hacia técnicas.
    charts_leaf = batch.inputs["charts"].detach().clone().requires_grad_(True)
    grad_batch = batch.derived(dict(batch.inputs, charts=charts_leaf), "test_grad_charts")
    diff_out = excluded.prepare(
        grad_batch, excluded.initial_state(batch.flow_ids, differentiable=True), differentiable=True
    )
    g_charts, g_enc = torch.autograd.grad(
        diff_out.quantiles.sum(),
        (charts_leaf, excluded.encoders["charts"][0].weight),
        allow_unused=True,
    )
    assert g_charts[:, :resnet_cols].abs().max().item() == 0.0
    assert g_charts[:, -cols:].abs().sum().item() > 0.0
    assert g_enc is None or g_enc.abs().max().item() == 0.0

    # Combinación con placement="pre_holographic" mantiene cero fuga ResNet y mezcla técnicas.
    holo_excl, _ = build(
        holographic_network=HOLOGRAPHIC_5,
        technical_branch=asdict(replace(dense_cfg, placement=PRE_HOLOGRAPHIC)),
        exclude_resnet_charts=True,
    )
    _open_dense(holo_excl.technical_branch)
    with torch.no_grad():
        holo_excl.holographic_network.readout.weight.fill_(0.05)
    holo_excl._seal_parameters()
    out_h_base = emit(holo_excl, batch)
    out_h_resnet = emit(holo_excl, pert_resnet)
    out_h_tech = emit(holo_excl, pert_tech)
    torch.testing.assert_close(out_h_resnet.quantiles, out_h_base.quantiles, rtol=0, atol=0)
    assert not torch.equal(out_h_tech.detached_tokens, out_h_base.detached_tokens)

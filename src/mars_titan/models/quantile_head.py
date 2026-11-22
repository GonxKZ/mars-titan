"""Cabeza común `quantile_head_v1`: cinco cuantiles ordenados y media de pinball.

La parametrización replica `Candidate::quantiles` de `native/src/candidate.cpp`:
una proyección lineal produce cinco valores sin restricción. El tercero es la
mediana libre y los demás se convierten en incrementos positivos con softplus,
acumulados desde la mediana hacia cada cola. El orden no decreciente se cumple
por construcción, también en coma flotante, porque restar o sumar un valor no
negativo nunca cruza el operando al redondear.

Con `median_gain` (`learned_median_gain_v1`) la mediana emitida es exp(g) por la mediana
libre, con g un escalar aprendido que empieza en cero, y las colas siguen siendo incrementos
sobre ella. Sirve cuando otra parte de la pérdida no depende de la escala de la mediana, como
el término de IC por sesión: su gradiente es ortogonal a la mediana, cada paso la agranda y
solo pinball la frena, de modo que el núcleo de la campaña emitía una mediana diez veces más
dispersa que la calibrada, con más error absoluto que predecir cero. Ese término tampoco
depende de g, así que a g solo lo ajusta pinball y absorbe la escala con un parámetro. Con
los 46 rasgos solos, la cabeza con ganancia deja el factor de mínimos absolutos de la mediana
en 0,95 (0,38 a 0,51 sin ella) y ordena igual o mejor (0,115 frente a 0,114 en validación).

La pérdida es la media de pinball con pesos iguales sobre los cinco niveles y la
predicción puntual es la mediana. En un residuo nulo se usa el subgradiente
medio (tau - 1/2), el mismo que da `torch.maximum` al repartir el empate. Así el
término de la mediana vale exactamente la mitad de `l1_loss`, también en el cero.
"""

import functools
import math

import torch
from torch import nn
from torch.nn import functional

from .quantile_routing import QuantileRouting

QUANTILE_HEAD = "quantile_head_v1"
MEDIAN_GAIN = "learned_median_gain_v1"
DETACHED_MEDIAN_GAIN = "detached_median_gain_v2"
SCORE_SCALE_SEPARATED = "score_scale_separated_v1"
MEDIAN_GAINS = (MEDIAN_GAIN, DETACHED_MEDIAN_GAIN, SCORE_SCALE_SEPARATED)
SCORE_SCALE_INITIAL = 0.14
SCORE_ZSCORE_CLAMP = 4.0
SCORE_ZSCORE_EPS = 1e-6
PINBALL = "pinball"
LEVELS = (0.025, 0.1, 0.5, 0.9, 0.975)
MEDIAN_INDEX = 2
# Columnas de las tablas de predicción, en el orden de LEVELS y del panel de evaluación.
QUANTILE_COLUMNS = (
    "quantile_0025",
    "quantile_0100",
    "quantile_0500",
    "quantile_0900",
    "quantile_0975",
)
CONTRACT = dict(
    schema_version=1,
    name=QUANTILE_HEAD,
    levels=list(LEVELS),
    columns=list(QUANTILE_COLUMNS),
    parametrization="free_median_softplus_increments_as_native_candidate",
    softplus=dict(beta=1, threshold=20),
    point_prediction="median",
    loss="mean_pinball_equal_level_weights",
    zero_residual_subgradient="midpoint_tau_minus_half",
)


def ordered_quantiles(raw):
    """Convertir [..., 5] valores libres en cinco cuantiles no decrecientes."""
    if not isinstance(raw, torch.Tensor) or raw.ndim < 1 or raw.shape[-1] != len(LEVELS):
        raise ValueError("La cabeza de cuantiles necesita cinco valores por fila")
    median = raw[..., MEDIAN_INDEX]
    return _assemble(raw, median, median)


def _assemble(raw, median, tail_location):
    """Construir los mismos valores, con vías de derivación explícitas para las colas."""
    lower = tail_location - functional.softplus(raw[..., 1])
    upper = tail_location + functional.softplus(raw[..., 3])
    return torch.stack(
        (
            lower - functional.softplus(raw[..., 0]),
            lower,
            median,
            upper,
            upper + functional.softplus(raw[..., 4]),
        ),
        dim=-1,
    )


def median(quantiles):
    """Predicción puntual de la cabeza, sin copiar ni recalcular."""
    if (
        not isinstance(quantiles, torch.Tensor)
        or quantiles.ndim < 1
        or quantiles.shape[-1] != len(LEVELS)
    ):
        raise ValueError("Se esperan cinco cuantiles por fila")
    return quantiles[..., MEDIAN_INDEX]


@functools.cache
def _levels(dtype, device):
    """Niveles en el dispositivo, creados una vez. Copiarlos en cada llamada sincronizaba la GPU.

    Solo se leen, así que compartir el tensor no cambia ningún valor ni gradiente. Se
    crean fuera de `inference_mode` para que el ajuste pueda guardarlos en su grafo.
    """
    with torch.inference_mode(False):
        return torch.tensor(LEVELS, dtype=dtype, device=device)


def pinball_loss(quantiles, target, *, reduction="mean"):
    """Media de pinball de los cinco niveles por fila y, opcionalmente, entre filas.

    Con residuo u = y - q, cada nivel aporta max(tau u, (tau - 1) u). `reduction="none"`
    devuelve una pérdida por fila para que el llamante pueda ponderar mercados.
    """
    if reduction not in ("mean", "none"):
        raise ValueError("La reducción debe ser mean o none")
    if (
        not isinstance(quantiles, torch.Tensor)
        or not isinstance(target, torch.Tensor)
        or quantiles.ndim != 2
        or quantiles.shape != (len(target), len(LEVELS))
        or target.ndim != 1
        or len(target) < 1
    ):
        raise ValueError("Los cuantiles deben tener forma [filas, 5] y el objetivo [filas]")
    if quantiles.dtype != target.dtype or quantiles.device != target.device:
        raise ValueError("Cuantiles y objetivo deben compartir precisión y dispositivo")
    if not quantiles.dtype.is_floating_point:
        raise ValueError("La pérdida pinball necesita valores reales")
    levels = _levels(quantiles.dtype, quantiles.device)
    residual = target.unsqueeze(-1) - quantiles
    per_row = torch.maximum(levels * residual, (levels - 1) * residual).mean(dim=-1)
    return per_row if reduction == "none" else per_row.mean()


def _market_zscore(scores, markets):
    """Estandarización transversal determinista por mercado, acotada a ±4."""
    if markets is None or scores.ndim != 1 or len(markets) != len(scores):
        raise ValueError(
            "score_scale_separated_v1 necesita puntuaciones 1D y el mercado de cada fila"
        )
    result = torch.zeros_like(scores)
    eps_sq = SCORE_ZSCORE_EPS * SCORE_ZSCORE_EPS
    for market in sorted(set(markets)):
        rows = torch.tensor(
            [index for index, value in enumerate(markets) if value == market],
            dtype=torch.int64,
            device=scores.device,
        )
        values = scores.index_select(0, rows)
        centered = values - values.mean()
        denom = torch.sqrt(centered.square().mean() + eps_sq)
        normalized = torch.clamp(centered / denom, -SCORE_ZSCORE_CLAMP, SCORE_ZSCORE_CLAMP)
        result = result.index_copy(0, rows, normalized)
    return result


class QuantileHead(nn.Linear):
    """Proyección lineal a cinco valores seguida de la parametrización ordenada.

    Hereda de `nn.Linear` para conservar `weight` y `bias`, su inicialización y los
    nombres del estado (`head.weight`, `head.bias`), como `head_weight` y `head_bias`
    en el candidato nativo. La salida tiene forma [filas, 5].
    """

    def __init__(
        self,
        in_features,
        *,
        device=None,
        dtype=None,
        routing=None,
        scaled=False,
        median_gain=False,
    ):
        if type(in_features) is not int or not 1 <= in_features <= 4096:
            raise ValueError("La anchura de entrada de la cabeza no es válida")
        if routing is not None and not isinstance(routing, QuantileRouting):
            raise ValueError("La ruta de cuantiles necesita QuantileRouting o None")
        if type(scaled) is not bool:
            raise ValueError("La escala de salida de la cabeza se declara con un booleano")
        if type(median_gain) is bool:
            mode = MEDIAN_GAIN if median_gain else None
        elif median_gain is None:
            mode = None
        elif type(median_gain) is str and median_gain in MEDIAN_GAINS:
            mode = median_gain
        else:
            raise ValueError(
                "La ganancia de la mediana se declara con un booleano o un modo admitido"
            )
        super().__init__(in_features, len(LEVELS), device=device, dtype=dtype)
        self.routing = routing
        self.median_gain_mode = mode
        # Sin la ganancia el parámetro no existe y el estado conserva sus nombres. Con ella
        # empieza en cero: exp(0) = 1 y la cabeza emite lo mismo que sin declararla.
        self.register_parameter(
            "median_gain",
            nn.Parameter(torch.zeros((), device=device, dtype=self.weight.dtype))
            if mode in (MEDIAN_GAIN, DETACHED_MEDIAN_GAIN)
            else None,
        )
        # Solo en `score_scale_separated_v1` se registran la escala y el desplazamiento.
        if mode == SCORE_SCALE_SEPARATED:
            initial_logit = math.log(math.expm1(SCORE_SCALE_INITIAL))
            self.register_parameter(
                "scale_logit",
                nn.Parameter(torch.tensor(initial_logit, device=device, dtype=self.weight.dtype)),
            )
            self.register_parameter(
                "median_shift",
                nn.Parameter(torch.zeros((), device=device, dtype=self.weight.dtype)),
            )
        else:
            self.register_parameter("scale_logit", None)
            self.register_parameter("median_shift", None)
        # Con `learning_scale` (#836) los cinco cuantiles se multiplican por la escala de las
        # etiquetas del ajuste. Sin ella no existe el buffer y el estado conserva sus nombres.
        self.scaled = scaled
        if scaled:
            self.register_buffer("output_scale", torch.ones((), dtype=self.weight.dtype))

    @property
    def session_level(self):
        """Si la cabeza normaliza puntuaciones entre todas las filas de cada mercado."""
        return self.median_gain_mode == SCORE_SCALE_SEPARATED

    def forward(self, value, markets=None):
        quantiles, _ = self.forward_with_score(value, markets=markets)
        return quantiles

    def forward_with_score(self, value, markets=None):
        """Devolver `(quantiles, score)` con la puntuación previa a la escala para el IC."""
        quantiles, score = self._quantiles_with_score(value, markets=markets)
        # Un factor positivo conserva el orden de los niveles.
        if self.scaled:
            quantiles = quantiles * self.output_scale
        return quantiles, score

    def _quantiles(self, value, markets=None):
        return self._quantiles_with_score(value, markets=markets)[0]

    def _quantiles_with_score(self, value, markets=None):
        raw = super().forward(value)
        raw_median = raw[..., MEDIAN_INDEX]
        mode = self.median_gain_mode
        routing = self.routing
        if mode == SCORE_SCALE_SEPARATED:
            score = _market_zscore(raw_median, markets)
            point = functional.softplus(self.scale_logit) * score.detach() + self.median_shift
            if routing is not None and not routing.encoder_from_spreads and torch.is_grad_enabled():
                spreads = functional.linear(value.detach(), self.weight, self.bias)
            else:
                spreads = raw
            return _assemble(spreads, point, point.detach()), score
        if mode == DETACHED_MEDIAN_GAIN:
            point = torch.exp(self.median_gain) * raw_median
            if routing is not None and not routing.encoder_from_spreads and torch.is_grad_enabled():
                spreads = functional.linear(value.detach(), self.weight, self.bias)
            else:
                spreads = raw
            return _assemble(spreads, point, point.detach()), raw_median
        point = raw_median
        if self.median_gain is not None:
            # Un factor positivo común conserva el signo y el orden de la mediana entre filas.
            point = torch.exp(self.median_gain) * point
        if (
            routing is None
            or (routing.median_from_tails and routing.encoder_from_spreads)
            or not torch.is_grad_enabled()
        ):
            return _assemble(raw, point, point), raw_median
        spreads = (
            raw
            if routing.encoder_from_spreads
            else functional.linear(value.detach(), self.weight, self.bias)
        )
        location = point if routing.median_from_tails else point.detach()
        return _assemble(spreads, point, location), raw_median


class ScaledLinear(nn.Linear):
    """Cabeza escalar cuya salida se multiplica por la escala de las etiquetas (#836)."""

    def __init__(self, in_features, *, device=None, dtype=None):
        super().__init__(in_features, 1, device=device, dtype=dtype)
        self.register_buffer("output_scale", torch.ones((), dtype=self.weight.dtype))

    def forward(self, value):
        return super().forward(value) * self.output_scale

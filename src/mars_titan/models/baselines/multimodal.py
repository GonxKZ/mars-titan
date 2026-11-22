"""Referencias científicas configurables, separadas de las sondas de coste."""

import math
from copy import deepcopy

import torch
from torch import nn

from mars_titan.data.price_windows import gate_price_window

from ..quantile_head import QUANTILE_HEAD, QuantileHead
from .dlinear import DLinear
from .transformer import CompactPriceTransformer, raise_nonfinite, transformer_options

# El orden coincide con data.input_policy.MODALITIES y con los bits de presencia.
MODALITIES = ("prices", "news", "charts", "fundamentals", "macro")
_RECURRENT = {"rnn": nn.RNN, "lstm": nn.LSTM, "gru": nn.GRU}
STRICT_FUSION = "strict_original"
# Mismo nombre que la identidad de FinancialPredictor para la misma semántica de fusión.
PRESENCE_FUSION = "zero_after_projection_then_concat_presence"
MASK_FUSIONS = (STRICT_FUSION, PRESENCE_FUSION)
SCALAR_HEAD = "scalar"
HEADS = (SCALAR_HEAD, QUANTILE_HEAD)


def validate_architecture(hidden_size, layers, dropout):
    if (
        type(hidden_size) is not int
        or hidden_size not in {32, 64, 128}
        or type(layers) is not int
        or layers not in {1, 2}
        or type(dropout) not in (int, float)
        or not math.isfinite(dropout)
        or dropout not in {0, 0.1, 0.2}
    ):
        raise ValueError("La arquitectura o regularización no pertenece al diseño experimental")
    return dict(hidden_size=hidden_size, layers=layers, dropout=float(dropout))


def transformer_batch_options(kind, batch_size):
    """Opción de lote del Transformer solo cuando el lote supera el contrato por defecto.

    Un caso con lotes de hasta 256 ventanas conserva el contrato y los checkpoints previos.
    Quien reconstruye el modelo desde el lote de su identidad obtiene el mismo contrato.
    """
    if kind == "transformer" and batch_size > CompactPriceTransformer.max_batch:
        return {"max_batch": batch_size}
    return {}


def fuse_modalities(
    price,
    inputs,
    encoders,
    fusion,
    presence=None,
    *,
    modulation=None,
    branch=None,
    news_intensity=None,
):
    """Fusión común de la representación de precios y las cuatro modalidades restantes.

    La comparten las referencias y el adaptador financiero de Titans, así que la semántica
    de las ausencias solo se define aquí. Sin presencia es la fusión estricta. Con ella, la
    proyección de cada modalidad ausente se anula después del sesgo y los cinco bits se
    concatenan al final. La representación de precios no se multiplica, porque el lector
    garantiza los precios y sus huecos ya llegan anulados por `gate_price_window`.
    `modulation` y `branch` son las dos opciones de PT6 del adaptador de Titans: la primera
    recibe los cinco bloques [lote, 5, H] y la presencia, y la segunda suma su salida a la
    de la fusión. Con `news_intensity` se concatena además el escalar `log1p(news_count)` al
    final de la entrada de fusión (`[5H + 5 + 1]`). Sin ellas el cálculo es el anterior.
    """
    representations = [price]
    for index, name in enumerate(MODALITIES[1:], 1):
        projected = encoders[name](inputs[name])
        if presence is not None:
            projected = projected * presence[:, index : index + 1]
        representations.append(projected)
    if modulation is not None:
        representations = [modulation(torch.stack(representations, dim=1), presence).flatten(1)]
    if presence is not None:
        representations.append(presence.to(dtype=fusion[0].weight.dtype))
    if news_intensity is not None:
        if not isinstance(news_intensity, torch.Tensor):
            raise ValueError("La intensidad de noticias debe ser un tensor")
        intensity = news_intensity.unsqueeze(-1) if news_intensity.ndim == 1 else news_intensity
        if intensity.ndim != 2 or intensity.shape != (price.shape[0], 1):
            raise ValueError("La intensidad de noticias debe tener forma [lote, 1]")
        if intensity.device != price.device:
            raise ValueError("La intensidad de noticias debe compartir dispositivo con la fusión")
        representations.append(intensity.to(dtype=fusion[0].weight.dtype))
    fusion_input = torch.cat(representations, dim=-1)
    fused = fusion(fusion_input)
    return fused if branch is None else fused + branch(fusion_input)


class MultimodalReference(nn.Module):
    """Fusión común con un codificador de precios y estado reiniciado por ventana.

    La profundidad controla la pila recurrente y las capas de fusión. DLinear
    conserva su descomposición temporal y solo amplía las capas de fusión.
    El dropout se aplica en la fusión, con el generador que guarda el checkpoint.
    La representación compartida permite añadir después una cabeza separada.
    Con la fusión con presencia, cada proyección de una modalidad ausente se
    anula y los cinco bits de presencia se concatenan antes de la fusión.
    La cabeza `quantile_head_v1` sustituye la salida escalar por cinco cuantiles
    ordenados. Se construye la última, así que el tronco consume el mismo
    generador y recibe los mismos pesos iniciales que la variante escalar.
    `max_batch` solo existe para el Transformer y amplía su lote admitido. Sin él,
    la configuración y los pesos coinciden con los anteriores.
    """

    def __init__(
        self,
        kind,
        dimensions,
        *,
        context=64,
        hidden_size=64,
        layers=1,
        dropout=0.0,
        transformer=None,
        mask_fusion=STRICT_FUSION,
        head=SCALAR_HEAD,
        max_batch=None,
        append_news_intensity=False,
    ):
        super().__init__()
        self.architecture = validate_architecture(hidden_size, layers, dropout)
        if not isinstance(mask_fusion, str) or mask_fusion not in MASK_FUSIONS:
            raise ValueError("La fusión de ausencias no pertenece al contrato de las referencias")
        if not isinstance(head, str) or head not in HEADS:
            raise ValueError("La cabeza de salida no pertenece al contrato de las referencias")
        if type(append_news_intensity) is not bool:
            raise ValueError("append_news_intensity debe ser un booleano explícito")
        self.emits_quantiles = head == QUANTILE_HEAD
        self.presence_fusion = mask_fusion == PRESENCE_FUSION
        self.append_news_intensity = append_news_intensity
        if (
            kind not in {*_RECURRENT, "dlinear", "transformer"}
            or set(dimensions) != set(MODALITIES)
            or any(type(d) is not int or not 1 <= d <= 2048 for d in dimensions.values())
            or type(context) is not int
            or not 2 <= context <= 512
        ):
            raise ValueError("La arquitectura, las dimensiones o el contexto no son válidos")
        if kind != "transformer" and (transformer is not None or max_batch is not None):
            raise ValueError("Las opciones Transformer requieren su codificador explícito")
        if kind == "transformer":
            self.architecture["transformer"] = transformer_options(transformer)
        self.max_batch = max_batch
        self.kind, self.dimensions, self.context = kind, dict(dimensions), context
        if kind in _RECURRENT:
            self.price_encoder = _RECURRENT[kind](
                dimensions["prices"],
                hidden_size,
                num_layers=layers,
                dropout=0.0,
                batch_first=True,
            )
        elif kind == "transformer":
            self.price_encoder = CompactPriceTransformer(
                dimensions["prices"],
                context=context,
                hidden_size=hidden_size,
                layers=layers,
                **self.architecture["transformer"],
                **({} if max_batch is None else {"max_batch": max_batch}),
            )
        else:
            kernel = min(25, context if context % 2 else context - 1)
            self.price_encoder = nn.Sequential(
                DLinear(context, kernel), nn.Linear(dimensions["prices"], hidden_size), nn.SiLU()
            )
        self.encoders = nn.ModuleDict(
            {
                name: nn.Sequential(nn.Linear(dimensions[name], hidden_size), nn.SiLU())
                for name in MODALITIES
                if name != "prices"
            }
        )
        blocks = []
        # Los bits de presencia y la intensidad opcional solo amplían la primera capa.
        presence_width = len(MODALITIES) if self.presence_fusion else 0
        intensity_width = 1 if self.append_news_intensity else 0
        for layer in range(layers):
            width = (
                len(MODALITIES) * hidden_size + presence_width + intensity_width
                if layer == 0
                else hidden_size
            )
            blocks.extend((nn.Linear(width, hidden_size), nn.SiLU(), nn.Dropout(dropout)))
        self.fusion = nn.Sequential(*blocks)
        self.head = QuantileHead(hidden_size) if self.emits_quantiles else nn.Linear(hidden_size, 1)

    @property
    def configuration(self):
        """Devolver argumentos resueltos y el contrato del codificador adicional."""
        result = dict(
            kind=self.kind,
            dimensions=dict(self.dimensions),
            context=self.context,
            **deepcopy(self.architecture),
        )
        if self.kind == "transformer":
            result["price_encoder_contract"] = self.price_encoder.configuration
        # Solo un lote máximo explícito añade el campo. Así la configuración se reconstruye.
        if self.max_batch is not None:
            result["max_batch"] = self.max_batch
        if self.presence_fusion:
            result["mask_fusion"] = PRESENCE_FUSION
        # La configuración escalar no cambia. Solo la variante de cuantiles añade el campo.
        if self.emits_quantiles:
            result["head"] = QUANTILE_HEAD
        if self.append_news_intensity:
            result["append_news_intensity"] = True
        return result

    def _presence(self, presence, batch, device):
        if not self.presence_fusion:
            if presence is not None:
                raise ValueError("La fusión estricta no admite bits de presencia")
            return None
        if (
            not isinstance(presence, torch.Tensor)
            or presence.dtype != torch.bool
            or presence.shape != (batch, len(MODALITIES))
            or presence.device != device
        ):
            raise ValueError("La presencia necesita cinco booleanos por ventana en su dispositivo")
        return presence

    def _news_intensity(self, news_intensity, batch, device, dtype):
        if not self.append_news_intensity:
            if news_intensity is not None:
                raise ValueError("El modelo no declara el canal de intensidad de noticias")
            return None
        if not isinstance(news_intensity, torch.Tensor) or news_intensity.device != device:
            raise ValueError("La intensidad de noticias necesita un tensor en el mismo dispositivo")
        if self.kind == "transformer" and (
            news_intensity.layout != torch.strided
            or news_intensity.is_nested
            or news_intensity.dtype != dtype
        ):
            raise ValueError("La intensidad de noticias debe ser densa y compartir dtype")
        intensity = news_intensity.unsqueeze(-1) if news_intensity.ndim == 1 else news_intensity
        if intensity.ndim != 2 or intensity.shape != (batch, 1):
            raise ValueError("La intensidad de noticias necesita forma [lote, 1]")
        return intensity

    def encode(self, inputs, presence=None, *, news_intensity=None):
        """Devolver la representación sin conservar estado entre llamadas.

        El lector garantiza precios y gráficos presentes. Como en FinancialPredictor,
        la proyección de precios no se multiplica y las cuatro restantes sí.
        """
        fused, checks = self._encode(inputs, presence, news_intensity=news_intensity)
        raise_nonfinite(checks)
        return fused

    def _encode(self, inputs, presence, *, news_intensity=None):
        """Representación y comprobaciones de finitud del Transformer, aún sin sincronizar.

        Las comprobaciones conservan el orden anterior: modalidades, precios, representación
        de precios y fusión. Se evalúan juntas al final, así que un valor no finito produce
        el mismo error sin esperar a la GPU en cada una.
        """
        checks = []
        if set(inputs) != set(MODALITIES):
            raise ValueError("Se requieren las cuatro modalidades y el contexto macro")
        if self.kind == "transformer" and any(
            not isinstance(value, torch.Tensor) or value.layout != torch.strided or value.is_nested
            for value in inputs.values()
        ):
            raise ValueError("Cada modalidad debe ser un tensor denso")
        prices = inputs["prices"]
        if prices.ndim != 3 or prices.shape[1:] != (self.context, self.dimensions["prices"]):
            raise ValueError("La ventana de precios no tiene la forma y contexto esperados")
        batch = prices.shape[0]
        if batch < 1 or any(
            inputs[name].shape != (batch, self.dimensions[name]) for name in self.encoders
        ):
            raise ValueError("Las modalidades no comparten el lote y las dimensiones esperadas")
        presence = self._presence(presence, batch, prices.device)
        intensity = self._news_intensity(news_intensity, batch, prices.device, prices.dtype)
        if self.kind == "transformer":
            if batch > self.price_encoder.max_batch:
                raise ValueError("El lote supera el presupuesto de la referencia Transformer")
            weights = self.price_encoder.projection.weight
            if any(value.dtype != weights.dtype for value in inputs.values()):
                raise ValueError("Las modalidades y el modelo deben compartir dtype")
            if any(value.device != weights.device for value in inputs.values()):
                raise ValueError("Las modalidades y el modelo deben compartir dispositivo")
            checks.extend(
                (inputs[name], "Las modalidades contienen valores no finitos")
                for name in self.encoders
            )
            if intensity is not None:
                checks.append((intensity, "La intensidad de noticias contiene valores no finitos"))
        # Un hueco de mercado llega con relleno cero y su bit. El modelo nunca lee el relleno.
        prices = gate_price_window(prices)
        if self.kind in _RECURRENT:
            _, hidden = self.price_encoder(prices)
            price = (hidden[0] if self.kind == "lstm" else hidden)[-1]
        elif self.kind == "transformer":
            price, encoder_checks = self.price_encoder.encode_last(prices)
            checks.extend(encoder_checks)
        else:
            price = self.price_encoder(prices)
        fused = fuse_modalities(
            price, inputs, self.encoders, self.fusion, presence, news_intensity=intensity
        )
        if self.kind == "transformer":
            checks.append((fused, "La fusión Transformer contiene valores no finitos"))
        return fused, checks

    def forward(self, inputs, presence=None, *, news_intensity=None):
        """Devolver [lote] con la cabeza escalar o [lote, 5] cuantiles ordenados."""
        output, checks = self.forward_pending(inputs, presence, news_intensity=news_intensity)
        raise_nonfinite(checks)
        return output

    def forward_pending(self, inputs, presence=None, *, news_intensity=None):
        """Salida de `forward` y sus comprobaciones de finitud, todavía sin sincronizar.

        Solo el Transformer tiene comprobaciones. Quien llama debe evaluarlas en el mismo
        orden antes de usar la salida, como hace `forward` con `raise_nonfinite`.
        """
        fused, checks = self._encode(inputs, presence, news_intensity=news_intensity)
        output = self.head(fused)
        if not self.emits_quantiles:
            output = output.squeeze(-1)
        if self.kind == "transformer":
            checks.append((output, "La salida Transformer contiene valores no finitos"))
        return output, checks

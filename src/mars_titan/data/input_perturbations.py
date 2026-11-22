"""Perturbaciones declaradas de las entradas en la lectura, para estudiar la robustez (#37).

Como la ablación de modalidades (`data.modality_ablation`), cada perturbación se aplica a la
tabla de muestras de un activo después de sus comprobaciones y la tabla resultante vuelve a
pasarlas. El modelo recibe lo mismo que ante datos reales con esa ausencia o ese ruido. Nada
se ajusta con los datos: ni escalas, ni umbrales, ni filas elegidas.

- `burst_absence`: noticias y fundamentales ausentes en ráfagas de días naturales. Los días
  desde el 1 de enero de 2000 se agrupan en bloques de `length_days` y cada bloque de cada
  activo queda ausente con probabilidad `share`. Las filas que ya carecían de la modalidad
  conservan su causa original y las demás reciben la causa `input_perturbation`.
- `multiplicative_noise`: cada valor observado se multiplica por `1 + scale · z`, con `z`
  normal estándar. Las máscaras por concepto, las edades y los bloques ausentes no cambian, y
  un valor cero sigue siendo cero. El ruido del macro depende del mercado y de la fecha, no
  del activo, para que todos los activos de una sesión lean el mismo macro.

Cada número aleatorio es una función de la semilla, el activo (o el mercado), la fecha de la
muestra y la posición en el vector (SplitMix64 y Box-Muller). No depende del orden ni del
agrupamiento de las filas, así que leer un activo entero o grupo a grupo da lo mismo.

Los precios llegan por otra lectura y no se perturban. Las filas duplicadas y la
disponibilidad posterior a la decisión no son perturbaciones que el modelo pueda recibir:
el lector las rechaza, y la declaración de robustez cita las pruebas que lo comprueban.
"""

import hashlib
import math

import numpy as np
import pyarrow as pa

from .input_policy import HISTORICAL_MASKED, MODALITIES, policy_identity
from .modality_ablation import (
    VARIANTS,
    ablate_samples,
    ablated_modalities,
    ablation_identity,
    absent_rows,
    list_column,
)

BURST = "burst_absence"
NOISE = "multiplicative_noise"
PRICE_BAD_TICK = "price_bad_tick_outliers"
TECHNICAL_STALE = "technical_stale_lag"
MARKET_BLACKOUT = "technical_market_blackout"
REASON = "input_perturbation"
SEED = 20261013
RANDOM = "splitmix64_box_muller"
# Intensidades fijadas en desarrollo, sin mirar resultados: un mes y un trimestre de
# sesiones para las ráfagas y un 10 % y un 50 % de ruido relativo.
PERTURBATIONS = {
    "burst_absence_21d_10pct": dict(
        kind=BURST, modalities=("news", "fundamentals"), length_days=21, share=0.1
    ),
    "burst_absence_63d_25pct": dict(
        kind=BURST, modalities=("news", "fundamentals"), length_days=63, share=0.25
    ),
    "noise_10pct": dict(
        kind=NOISE, modalities=("news", "charts", "fundamentals", "macro"), scale=0.1
    ),
    "noise_50pct": dict(
        kind=NOISE, modalities=("news", "charts", "fundamentals", "macro"), scale=0.5
    ),
}
# Perturbaciones adversarias opt-in sobre precios y rasgos técnicos (#9 Bug #8).
# Permanecen fuera de `PERTURBATIONS` para no alterar el contrato previo de robustez.
ADVERSARIAL_PERTURBATIONS = {
    "price_bad_tick_5pct_5sigma": dict(kind=PRICE_BAD_TICK, target="prices", rate=0.05, sigma=5.0),
    "technical_stale_1d": dict(kind=TECHNICAL_STALE, target="technical_features", lag_days=1),
    "technical_stale_5d": dict(kind=TECHNICAL_STALE, target="technical_features", lag_days=5),
    "technical_stale_1_to_5d": dict(
        kind=TECHNICAL_STALE, target="technical_features", min_lag_days=1, max_lag_days=5
    ),
    "technical_market_blackout": dict(kind=MARKET_BLACKOUT, target="technical_features"),
}
_DAY_US = 86_400_000_000
_ORIGIN_US = 946_684_800_000_000  # 2000-01-01 00:00 UTC
_GOLDEN = np.uint64(0x9E3779B97F4A7C15)
# Bloques numéricos con valor, máscara y edad por concepto. Solo se perturba el valor.
_CATALOGUED = {"fundamentals", "macro"}


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def check_spec(spec):
    """Exigir una perturbación completa, con modalidades e intensidad válidas."""
    _require(isinstance(spec, dict), "La perturbación debe ser un objeto")
    modalities = spec.get("modalities")
    _require(
        isinstance(modalities, tuple)
        and modalities
        and len(set(modalities)) == len(modalities)
        and set(modalities) <= set(MODALITIES) - {"prices"},
        "La perturbación necesita modalidades declaradas y distintas, sin precios",
    )
    if spec.get("kind") == BURST:
        _require(
            set(spec) == {"kind", "modalities", "length_days", "share"}
            and set(modalities) <= {"news", "fundamentals"}
            and type(spec["length_days"]) is int
            and 1 <= spec["length_days"] <= 366
            and isinstance(spec["share"], float)
            and 0 <= spec["share"] <= 1,
            "La ráfaga necesita noticias o fundamentales, una duración y una proporción",
        )
    else:
        _require(
            spec.get("kind") == NOISE
            and set(spec) == {"kind", "modalities", "scale"}
            and isinstance(spec["scale"], float)
            and 0 <= spec["scale"] <= 1,
            "La perturbación declarada no existe o su intensidad no es válida",
        )
    return spec


def _mix(values):
    """SplitMix64 sobre enteros sin signo de 64 bits, con desbordamiento modular."""
    with np.errstate(over="ignore"):
        values = values + _GOLDEN
        values = (values ^ (values >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        values = (values ^ (values >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return values ^ (values >> np.uint64(31))


def _key(*parts):
    text = ":".join(str(part) for part in (SEED, *parts))
    return np.uint64(int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "big"))


def _uniform(key, counters, width):
    """Uniformes en [0, 1) por contador y posición, sin estado compartido entre filas."""
    rows = _mix(key ^ _mix(np.asarray(counters).astype(np.uint64)))
    with np.errstate(over="ignore"):
        cells = rows[:, None] + np.arange(1, width + 1, dtype=np.uint64)[None, :] * _GOLDEN
    return (_mix(cells) >> np.uint64(11)).astype(np.float64) * 2.0**-53


def _normal(key, counters, width):
    pairs = _uniform(key, counters, 2 * width)
    radius = np.sqrt(-2.0 * np.log1p(-pairs[:, :width]))
    return radius * np.cos(2.0 * math.pi * pairs[:, width:])


def _moments(table):
    column = table["prediction_at"].combine_chunks()
    _require(
        pa.types.is_timestamp(column.type) and column.type.tz and not column.null_count,
        "Las fechas de las muestras necesitan zona y no pueden faltar",
    )
    return column.cast(pa.timestamp("us", tz="UTC")).cast(pa.int64()).to_numpy()


def burst_rows(asset, moments, length_days, share):
    """Filas de un activo dentro de una ráfaga, según el bloque de días de cada fecha."""
    moments = np.asarray(moments, dtype=np.int64)
    _require(not len(moments) or moments.min() >= _ORIGIN_US, "La muestra es anterior a 2000")
    blocks = (moments - _ORIGIN_US) // (_DAY_US * length_days)
    return _uniform(_key(BURST, asset, length_days), blocks, 1)[:, 0] < share


def days_since_burst(asset, moments, length_days, share, horizon_days):
    """Días desde el final de la última ráfaga anterior de cada fila de un activo.

    Una ráfaga ocupa los días `[b · length_days, (b + 1) · length_days)` desde 2000 y el
    primer día limpio cuenta como 0. Las filas dentro de una ráfaga, sin ninguna ráfaga
    anterior desde 2000 o a `horizon_days` días o más de la última reciben NaN. Usa el mismo
    generador que `burst_rows`, así que no hace falta leer las entradas perturbadas.
    """
    moments = np.asarray(moments, dtype=np.int64)
    _require(type(horizon_days) is int and horizon_days >= 1, "El horizonte debe ser positivo")
    if not len(moments):
        return np.zeros(0)
    _require(moments.min() >= _ORIGIN_US, "La muestra es anterior a 2000")
    days = (moments - _ORIGIN_US) // _DAY_US
    blocks = days // length_days
    # Bloques desde el que puede contener la última ráfaga dentro del horizonte.
    first = max(0, int(blocks.min()) - horizon_days // length_days - 1)
    grid = np.arange(first, int(blocks.max()) + 1)
    flags = _uniform(_key(BURST, asset, length_days), grid, 1)[:, 0] < share
    last = np.maximum.accumulate(np.where(flags, grid, -1))
    position = blocks - first
    # Fuera de una ráfaga, la última hasta el bloque actual es la última anterior a él.
    previous = last[position]
    since = (days - (previous + 1) * length_days).astype(np.float64)
    clean = ~flags[position] & (previous >= 0) & (since < horizon_days)
    return np.where(clean, since, np.nan)


def _noisy(table, spec, asset):
    count = len(table)
    moments = _moments(table)
    presence = (
        table["presence"].combine_chunks().flatten().to_numpy(zero_copy_only=False)
    ).reshape(count, len(MODALITIES))
    market = asset.split("/", 1)[0]
    for name in spec["modalities"]:
        vector = table[name].combine_chunks()
        values = vector.flatten().to_numpy(zero_copy_only=False)
        width = len(values) // count
        values = values.reshape(count, width).copy()
        observed = presence[:, MODALITIES.index(name)]
        data = width // 3 if name in _CATALOGUED else width
        noisy = np.repeat(observed[:, None], data, axis=1)
        if name in _CATALOGUED:
            # Valor, máscara y edad: solo los conceptos observados de un bloque presente.
            noisy &= values[:, data : 2 * data] == 1
        key = _key(NOISE, market if name == "macro" else asset, name)
        factor = 1.0 + spec["scale"] * _normal(key, moments, data)
        changed = values[:, :data].astype(np.float64) * factor
        values[:, :data] = np.where(noisy, changed.astype(values.dtype), values[:, :data])
        table = table.set_column(
            table.schema.get_field_index(name),
            name,
            list_column(pa.array(values.ravel()), width, vector.type),
        )
    return table


def perturb_samples(table, spec, asset):
    """Tabla de muestras de `asset` (`mercado/símbolo`) con la perturbación aplicada."""
    check_spec(spec)
    _require(isinstance(asset, str) and "/" in asset, "La perturbación necesita el activo")
    if not len(table):
        return table
    if spec["kind"] == BURST:
        rows = burst_rows(asset, _moments(table), spec["length_days"], spec["share"])
        return absent_rows(table, spec["modalities"], rows, REASON)
    return _noisy(table, spec, asset)


def perturbation_identity(variant):
    """Campos que identifican una perturbación declarada en recibos e informes."""
    _require(variant in PERTURBATIONS, "La perturbación de entradas no está declarada")
    spec = PERTURBATIONS[variant]
    return dict(
        variant=variant,
        **{key: list(value) if key == "modalities" else value for key, value in spec.items()},
        seed=SEED,
        random=RANDOM,
        missing_reason=REASON if spec["kind"] == BURST else None,
        mask_contract=policy_identity(HISTORICAL_MASKED)["mask_contract"],
    )


# Variantes de lectura: ablaciones de modalidades y perturbaciones declaradas.


def variant_modalities(variant):
    """Modalidades que cambia una variante de lectura declarada."""
    if variant in PERTURBATIONS:
        return PERTURBATIONS[variant]["modalities"]
    return ablated_modalities(variant)


def variant_identity(variant):
    """Identidad de una variante de lectura en recibos e informes."""
    if variant in PERTURBATIONS:
        return perturbation_identity(variant)
    return ablation_identity(variant)


def read_variant(table, variant, asset):
    """Aplicar una variante de lectura a la tabla de muestras de un activo."""
    if variant in PERTURBATIONS:
        return perturb_samples(table, PERTURBATIONS[variant], asset)
    _require(variant in VARIANTS, "La variante de lectura no está declarada")
    return ablate_samples(table, variant)


def check_adversarial_spec(spec):
    """Validar una perturbación adversaria opt-in sobre precios o rasgos técnicos."""
    _require(isinstance(spec, dict), "La perturbación adversaria debe ser un objeto")
    kind = spec.get("kind")
    target = spec.get("target")
    if kind == PRICE_BAD_TICK:
        _require(
            target == "prices"
            and set(spec) == {"kind", "target", "rate", "sigma"}
            and isinstance(spec["rate"], float)
            and math.isfinite(spec["rate"])
            and 0.0 <= spec["rate"] <= 1.0
            and isinstance(spec["sigma"], float)
            and math.isfinite(spec["sigma"])
            and 0.0 <= spec["sigma"] <= 20.0,
            "La perturbación de ticks anómalos necesita rate en [0, 1] y sigma en [0, 20]",
        )
    elif kind == TECHNICAL_STALE:
        if "lag_days" in spec:
            _require(
                target == "technical_features"
                and set(spec) == {"kind", "target", "lag_days"}
                and type(spec["lag_days"]) is int
                and 1 <= spec["lag_days"] <= 21,
                "El retardo técnico fijo necesita lag_days entero entre 1 y 21",
            )
        else:
            _require(
                target == "technical_features"
                and set(spec) == {"kind", "target", "min_lag_days", "max_lag_days"}
                and type(spec["min_lag_days"]) is int
                and type(spec["max_lag_days"]) is int
                and 1 <= spec["min_lag_days"] <= spec["max_lag_days"] <= 21,
                "El retardo técnico variable necesita min_lag_days <= max_lag_days en [1, 21]",
            )
    elif kind == MARKET_BLACKOUT:
        _require(
            target == "technical_features" and set(spec) == {"kind", "target"},
            "El apagón del factor de mercado solo declara kind y target",
        )
    else:
        raise ValueError("La perturbación adversaria declarada no existe")
    return spec


def adversarial_identity(variant):
    """Campos que identifican una perturbación adversaria opt-in."""
    _require(
        variant in ADVERSARIAL_PERTURBATIONS,
        "La perturbación adversaria de entradas no está declarada",
    )
    spec = check_adversarial_spec(ADVERSARIAL_PERTURBATIONS[variant])
    return dict(variant=variant, **spec, seed=SEED, random=RANDOM)


def perturb_prices(prices, moments, spec, asset):
    """Inyectar ticks anómalos ±sigma·σ_local en un porcentaje de filas de precios.

    Admite tanto tablas OHLCV `[filas, 5]` como ventanas log-relativas `[filas, contexto, 5|6]`.
    Cada fila se decide de forma determinista con SplitMix64 a partir de `(asset, moment)`,
    preservando valores finitos, precios positivos y `high >= max(open, close) >= low`.
    """
    check_adversarial_spec(spec)
    _require(spec["kind"] == PRICE_BAD_TICK, "perturb_prices solo aplica price_bad_tick_outliers")
    _require(isinstance(asset, str) and "/" in asset, "La perturbación necesita el activo")
    array = np.array(prices, copy=True)
    moments = np.asarray(moments, dtype=np.int64)
    _require(
        array.ndim in (2, 3) and len(moments) == len(array),
        "Los precios y sus instantes deben compartir longitud",
    )
    if not len(array) or spec["rate"] == 0.0 or spec["sigma"] == 0.0:
        return array
    mask = _uniform(_key(PRICE_BAD_TICK, asset, "mask"), moments, 1)[:, 0] < spec["rate"]
    if not mask.any():
        return array
    signs = np.where(
        _uniform(_key(PRICE_BAD_TICK, asset, "sign"), moments, 1)[:, 0] < 0.5, 1.0, -1.0
    )
    if array.ndim == 2:
        _require(array.shape[1] == 5, "La tabla OHLCV necesita cinco columnas")
        closes = array[:, 3].astype(np.float64)
        with np.errstate(divide="ignore", invalid="ignore"):
            log_ret = np.diff(
                np.log(np.maximum(closes, 1e-12)), prepend=np.log(max(closes[0], 1e-12))
            )
        # Escala local causal: desviación media absoluta móvil sobre las 21 sesiones anteriores.
        local_sigma = np.full(len(array), 0.02, dtype=np.float64)
        for row in np.flatnonzero(mask):
            start = max(1, int(row) - 21)
            window = log_ret[start : row + 1]
            if len(window) >= 3:
                mad = float(np.median(np.abs(window - np.median(window))))
                local_sigma[row] = max(1.4826 * mad, 0.01)
        shocks = np.clip(signs * spec["sigma"] * local_sigma, -3.0, 3.0)
        factors = np.exp(shocks[mask])[:, None]
        updated = array[mask, :4].astype(np.float64) * factors
        # Conservar el orden OHLC y la positividad en el tipo de salida.
        opened, high, low, close = updated.T
        high = np.maximum(high, np.maximum(opened, close))
        low = np.minimum(low, np.minimum(opened, close))
        array[mask, 0] = opened.astype(array.dtype)
        array[mask, 1] = high.astype(array.dtype)
        array[mask, 2] = low.astype(array.dtype)
        array[mask, 3] = close.astype(array.dtype)
        return array
    _require(array.shape[2] in (5, 6), "La ventana de precios necesita cinco o seis canales")
    for row in np.flatnonzero(mask):
        window = array[row]
        present = window[:, 5] > 0 if array.shape[2] == 6 else np.ones(array.shape[1], dtype=bool)
        observed = np.flatnonzero(present)
        if not len(observed):
            continue
        last = int(observed[-1])
        closes = window[observed, 3].astype(np.float64)
        if len(closes) >= 4:
            diffs = np.diff(closes)
            mad = float(np.median(np.abs(diffs - np.median(diffs))))
            sigma_local = max(1.4826 * mad, 0.01)
        else:
            sigma_local = 0.02
        delta = float(np.clip(signs[row] * spec["sigma"] * sigma_local, -3.0, 3.0))
        shifted = window[last, :4].astype(np.float64) + delta
        o_val, h_val, l_val, c_val = shifted
        h_val = max(h_val, o_val, c_val)
        l_val = min(l_val, o_val, c_val)
        array[row, last, :4] = np.array([o_val, h_val, l_val, c_val], dtype=array.dtype)
    return array


def perturb_technical_features(features, version, spec, *, asset=None, moments=None):
    """Perturbar la matriz de rasgos técnicos (`stale_lag` o `market_blackout`).

    - `technical_stale_lag`: sustituye cada fila `t` por una fila pasada `max(0, t - lag)`
      estrictamente causal (con retardo fijo `lag_days` o aleatorio determinista por fila en
      `[min_lag_days, max_lag_days]`).
    - `technical_market_blackout`: apaga el factor de mercado poniendo a cero todas las
      columnas del modelo de mercado (`has_market_model = 0` y sus 4 o 9 rasgos derivados).
    """
    from . import technical_features

    check_adversarial_spec(spec)
    _require(version in technical_features.VERSIONS, "La versión de rasgos técnicos no existe")
    names = technical_features.VERSIONS[version]
    array = np.array(features, copy=True)
    _require(
        array.ndim == 2 and array.shape[1] == len(names),
        "La matriz técnica no coincide con las columnas de su versión",
    )
    if not len(array):
        return array
    if spec["kind"] == TECHNICAL_STALE:
        rows = len(array)
        if "lag_days" in spec:
            lags = np.full(rows, spec["lag_days"], dtype=np.int64)
        else:
            _require(
                isinstance(asset, str) and "/" in asset and moments is not None,
                "El retardo técnico variable necesita activo e instantes",
            )
            moments = np.asarray(moments, dtype=np.int64)
            _require(len(moments) == rows, "Los instantes deben alinear con las filas técnicas")
            low, high = spec["min_lag_days"], spec["max_lag_days"]
            draws = _uniform(_key(TECHNICAL_STALE, asset, low, high), moments, 1)[:, 0]
            lags = low + np.floor(draws * (high - low + 1)).astype(np.int64)
            lags = np.clip(lags, low, high)
        source_rows = np.maximum(np.arange(rows, dtype=np.int64) - lags, 0)
        return array[source_rows].copy()
    if spec["kind"] == MARKET_BLACKOUT:
        blackout = (
            technical_features.MARKET_MODEL_COLUMNS_V1
            if version == technical_features.NAME
            else technical_features.MARKET_MODEL_COLUMNS_V2
        )
        for column in blackout:
            array[:, names.index(column)] = 0.0
        return array
    raise ValueError("perturb_technical_features solo admite retardos o apagón de mercado")

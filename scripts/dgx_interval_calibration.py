#!/usr/bin/env python3
"""Recalibración puntual y de intervalos cuantílicos mediante CQR-r Mondrian, CDF por sesión y ACI.

Este módulo ofrece funciones puras y deterministas para recalibrar un modelo
que emite, por fila, una predicción puntual y cinco cuantiles ordenados
(0,025; 0,1; 0,5; 0,9 y 0,975) sobre observaciones agrupadas en sesiones.

Incluye:
- Escala puntual óptima en norma L1 (`lad_scale`).
- Margen conformal por sesiones (`conformal_margin`) y mediante acumulación de
  CDF ponderada por sesión con decaimiento exponencial ``rho=0.985`` y
  corrección de muestra finita ``(1 + 1/S)`` (`session_cdf_margin`), eliminando
  el exceso de conservadurismo del doble cuantil.
- CQR-r asimétrico localmente normalizado con estratos de Mondrian
  (`3x3 vol x liq` para 80 %, `3 vol` para 95 %) (`recalibrate_mondrian_cqr_r`).
- Inferencia conformal adaptativa en línea estrictamente causal con barrera de
  madurez ``target_available_at`` (`causal_online_aci`, ``gamma=0.015``).
- Diagnósticos de fiabilidad: contraste de independencia de Christoffersen,
  equilibrio de colas, cobertura en el peor estrato, puntuación de Winkler y
  verificación de ausencia de cruces cuantílicos.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

__all__ = (
    "QUANTILE_LEVELS",
    "apply",
    "assign_mondrian_strata",
    "causal_online_aci",
    "christoffersen_test",
    "conformal_margin",
    "evaluate",
    "lad_scale",
    "main",
    "markdown",
    "recalibrate",
    "recalibrate_mondrian_cqr_r",
    "session_cdf_margin",
    "winkler_score",
)

QUANTILE_LEVELS: tuple[float, ...] = (0.025, 0.1, 0.5, 0.9, 0.975)
_MEDIAN_INDEX: int = 2
_SUPPORTED_CENTER: str = "scaled_prediction"
_DEFAULT_COVERAGE_LEVELS: tuple[tuple[float, float], ...] = (
    (0.1, 0.9),
    (0.025, 0.975),
)
_DEFAULT_RHO: float = 0.985
_DEFAULT_ACI_GAMMA: float = 0.015
_MIN_SCALE_DENOM: float = 1e-4
_MIN_STRATUM_ROWS: int = 15


def _validate_real_scalar(value: object, name: str) -> float:
    """Valida que un valor sea un escalar real finito (no booleano)."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value,
        (int, float, np.integer, np.floating),
    ):
        raise ValueError(f"«{name}» debe ser un número real finito.")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"«{name}» debe ser finito.")
    return result


def _validate_1d_float(values: ArrayLike, name: str) -> NDArray[np.float64]:
    """Valida un vector 1D no vacío de números reales finitos."""
    try:
        arr = np.asarray(values)
    except Exception as exc:  # pragma: no cover
        raise ValueError(f"«{name}» no se puede convertir en matriz numérica.") from exc

    if arr.ndim != 1:
        raise ValueError(f"«{name}» debe ser un vector 1D; se recibió forma {arr.shape}.")
    if arr.size == 0:
        raise ValueError(f"«{name}» no puede estar vacío.")
    if arr.dtype == np.bool_ or not (
        np.issubdtype(arr.dtype, np.integer) or np.issubdtype(arr.dtype, np.floating)
    ):
        raise ValueError(f"«{name}» debe contener valores numéricos reales.")

    out = arr.astype(np.float64, copy=False)
    if not np.all(np.isfinite(out)):
        raise ValueError(f"«{name}» contiene valores no finitos (NaN o infinito).")
    return out


def _validate_1d_int(values: ArrayLike, name: str) -> NDArray[np.integer[Any]]:
    """Valida un vector 1D no vacío de enteros (no booleanos)."""
    try:
        arr = np.asarray(values)
    except Exception as exc:  # pragma: no cover
        raise ValueError(f"«{name}» no se puede convertir en vector de enteros.") from exc

    if arr.ndim != 1:
        raise ValueError(f"«{name}» debe ser un vector 1D; se recibió forma {arr.shape}.")
    if arr.size == 0:
        raise ValueError(f"«{name}» no puede estar vacío.")
    if arr.dtype == np.bool_ or not np.issubdtype(arr.dtype, np.integer):
        raise ValueError(f"«{name}» debe contener exclusivamente enteros.")
    return arr


def _validate_quantiles(values: ArrayLike, expected_rows: int) -> NDArray[np.float64]:
    """Valida la matriz 2D [filas, 5] de cuantiles emitidos."""
    try:
        arr = np.asarray(values)
    except Exception as exc:  # pragma: no cover
        raise ValueError("«quantiles» no se puede convertir en matriz numérica.") from exc

    if arr.ndim != 2 or arr.shape[1] != len(QUANTILE_LEVELS):
        raise ValueError(
            f"«quantiles» debe tener forma [filas, {len(QUANTILE_LEVELS)}]; se recibió {arr.shape}."
        )
    if arr.shape[0] == 0:
        raise ValueError("«quantiles» no puede estar vacío.")
    if arr.shape[0] != expected_rows:
        raise ValueError(
            f"«quantiles» debe tener {expected_rows} filas; se recibieron {arr.shape[0]}."
        )
    if arr.dtype == np.bool_ or not (
        np.issubdtype(arr.dtype, np.integer) or np.issubdtype(arr.dtype, np.floating)
    ):
        raise ValueError("«quantiles» debe contener valores numéricos reales.")

    out = arr.astype(np.float64, copy=False)
    if not np.all(np.isfinite(out)):
        raise ValueError("«quantiles» contiene valores no finitos (NaN o infinito).")
    return out


def _validate_mapping(
    obj: object,
    name: str,
    required_keys: tuple[str, ...],
) -> Mapping[str, Any]:
    """Valida que un argumento sea un diccionario con las claves requeridas."""
    if not isinstance(obj, Mapping):
        raise ValueError(f"«{name}» debe ser un diccionario.")
    missing = [key for key in required_keys if key not in obj]
    if missing:
        keys_str = ", ".join(missing)
        raise ValueError(f"Faltan claves obligatorias en «{name}»: {keys_str}.")
    return obj


def _resolve_quantile_level(level: object, name: str) -> tuple[int, float]:
    """Resuelve un nivel cuantílico a su índice de columna y valor canónico."""
    value = _validate_real_scalar(level, name)
    for idx, canonical in enumerate(QUANTILE_LEVELS):
        if math.isclose(value, canonical, rel_tol=0.0, abs_tol=1e-12):
            return idx, canonical
    raise ValueError(
        f"«{name}» ({value}) no es un nivel cuantílico admitido; "
        f"niveles válidos: {QUANTILE_LEVELS}."
    )


def _validate_coverage_levels(
    coverage_levels: Sequence[Sequence[float]],
) -> tuple[tuple[int, float, int, float], ...]:
    """Valida la secuencia de pares (lower_level, upper_level)."""
    if isinstance(coverage_levels, (str, bytes)) or not isinstance(
        coverage_levels,
        Sequence,
    ):
        raise ValueError("«coverage_levels» debe ser una secuencia no vacía de pares.")
    if len(coverage_levels) == 0:
        raise ValueError("«coverage_levels» no puede estar vacío.")

    resolved: list[tuple[int, float, int, float]] = []
    for position, pair in enumerate(coverage_levels):
        if isinstance(pair, (str, bytes)) or not isinstance(pair, Sequence) or len(pair) != 2:
            raise ValueError(
                f"El elemento {position} de «coverage_levels» debe ser un par "
                "(lower_level, upper_level)."
            )
        low_idx, low_q = _resolve_quantile_level(pair[0], f"coverage_levels[{position}][0]")
        high_idx, high_q = _resolve_quantile_level(pair[1], f"coverage_levels[{position}][1]")
        if not (low_q < high_q):
            raise ValueError(
                f"En coverage_levels[{position}], lower_level ({low_q}) debe ser "
                f"estrictamente menor que upper_level ({high_q})."
            )
        coverage = high_q - low_q
        if not (0.0 < coverage < 1.0):  # pragma: no cover
            raise ValueError(
                f"La cobertura nominal ({coverage}) debe pertenecer al intervalo (0, 1)."
            )
        resolved.append((low_idx, low_q, high_idx, high_q))
    return tuple(resolved)


def _validate_calibrated(
    calibrated: Mapping[str, Any],
) -> tuple[float, tuple[tuple[int, float, int, float, float, dict[str, Any]], ...]]:
    """Valida el diccionario producido por recalibrate o recalibrate_mondrian_cqr_r."""
    cal = _validate_mapping(calibrated, "calibrated", ("scale", "center", "intervals"))
    scale = _validate_real_scalar(cal["scale"], "calibrated['scale']")
    if scale < 0.0:
        raise ValueError("«calibrated['scale']» debe ser mayor o igual que 0.")
    if cal["center"] != _SUPPORTED_CENTER:
        raise ValueError(
            f"«calibrated['center']» debe ser '{_SUPPORTED_CENTER}'; se recibió {cal['center']!r}."
        )

    intervals_raw = cal["intervals"]
    if isinstance(intervals_raw, (str, bytes)) or not isinstance(intervals_raw, Sequence):
        raise ValueError("«calibrated['intervals']» debe ser una secuencia no vacía.")
    if len(intervals_raw) == 0:
        raise ValueError("«calibrated['intervals']» no puede estar vacío.")

    parsed: list[tuple[int, float, int, float, float, dict[str, Any]]] = []
    for idx, entry in enumerate(intervals_raw):
        item = _validate_mapping(
            entry,
            f"calibrated['intervals'][{idx}]",
            ("lower_level", "upper_level", "margin"),
        )
        low_idx, low_q = _resolve_quantile_level(
            item["lower_level"],
            f"calibrated['intervals'][{idx}]['lower_level']",
        )
        high_idx, high_q = _resolve_quantile_level(
            item["upper_level"],
            f"calibrated['intervals'][{idx}]['upper_level']",
        )
        if not (low_q < high_q):
            raise ValueError(
                f"En calibrated['intervals'][{idx}], lower_level debe ser menor que upper_level."
            )
        if "coverage" in item:
            cov = _validate_real_scalar(
                item["coverage"],
                f"calibrated['intervals'][{idx}]['coverage']",
            )
            if not (0.0 < cov < 1.0):
                raise ValueError(
                    f"«calibrated['intervals'][{idx}]['coverage']» debe estar en (0, 1)."
                )
        margin = _validate_real_scalar(
            item["margin"],
            f"calibrated['intervals'][{idx}]['margin']",
        )
        parsed.append((low_idx, low_q, high_idx, high_q, margin, dict(item)))

    return scale, tuple(parsed)


def _group_by_session(
    sessions: NDArray[np.integer[Any]],
) -> tuple[NDArray[np.intp], NDArray[np.intp]]:
    """Devuelve índices de ordenación y puntos de corte por sesión única."""
    order = np.argsort(sessions, kind="mergesort")
    sorted_sessions = sessions[order]
    _, split_indices = np.unique(sorted_sessions, return_index=True)
    return order, split_indices


def _recenter_bounds(
    center: NDArray[np.float64],
    quantiles: NDArray[np.float64],
    low_idx: int,
    high_idx: int,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Recentra un intervalo conservando sus distancias al cuantil 0,5 emitido."""
    q_median = quantiles[:, _MEDIAN_INDEX]
    lower = center - (q_median - quantiles[:, low_idx])
    upper = center + (quantiles[:, high_idx] - q_median)
    return lower, upper


def _local_scale_denominator(
    quantiles: NDArray[np.float64],
    low_idx: int,
    high_idx: int,
    volatility: NDArray[np.float64] | None = None,
) -> NDArray[np.float64]:
    """Escala local ``d_{t,i} = max(q_high - q_low, 0.25 * sigma_res, 1e-4)``."""
    spread = np.maximum(quantiles[:, high_idx] - quantiles[:, low_idx], _MIN_SCALE_DENOM)
    if volatility is not None:
        vol = np.where(np.isfinite(volatility), np.maximum(volatility, 0.0), 0.0)
        spread = np.maximum(spread, 0.25 * vol)
    return spread


def _tercile_bins(values: NDArray[np.float64]) -> NDArray[np.int64]:
    """Asigna cada elemento finito a su tercil {0, 1, 2} por rango medio determinista."""
    n = values.size
    if n == 0:
        return np.empty(0, dtype=np.int64)
    clean = np.where(
        np.isfinite(values), values, np.nanmedian(values) if np.isfinite(values).any() else 0.0
    )
    order = np.argsort(clean, kind="mergesort")
    ranks = np.empty(n, dtype=np.int64)
    ranks[order] = np.arange(n, dtype=np.int64)
    return (3 * ranks) // max(n, 1)


def assign_mondrian_strata(
    sessions: ArrayLike,
    nominal: float,
    volatility: ArrayLike | None = None,
    liquidity: ArrayLike | None = None,
) -> tuple[NDArray[np.int64], int]:
    """Asigna estratos de Mondrian por sesión usando volatilidad y liquidez sin ajustar.

    - Para cobertura nominal <= 0,85 (intervalo del 80 %): ``G = 9`` estratos
      (rejilla ``3 x 3`` de terciles ``vol x liq``) si se suministran ambos;
      ``G = 3`` si solo hay volatilidad; ``G = 1`` si no se suministra ninguno.
    - Para cobertura nominal > 0,85 (intervalo del 95 %): ``G = 3`` estratos
      (terciles de volatilidad) si hay volatilidad; ``G = 1`` en caso contrario.
    """
    sess = _validate_1d_int(sessions, "sessions")
    cov = _validate_real_scalar(nominal, "nominal")
    n = sess.size
    if volatility is None:
        return np.zeros(n, dtype=np.int64), 1

    vol = _validate_1d_float(volatility, "volatility")
    if vol.size != n:
        raise ValueError("«volatility» debe tener la misma longitud que «sessions».")
    liq: NDArray[np.float64] | None = None
    if liquidity is not None and cov <= 0.85:
        liq = _validate_1d_float(liquidity, "liquidity")
        if liq.size != n:
            raise ValueError("«liquidity» debe tener la misma longitud que «sessions».")

    order, split_indices = _group_by_session(sess)
    groups = np.split(order, split_indices[1:])
    strata = np.zeros(n, dtype=np.int64)
    n_strata = 9 if liq is not None else 3

    for idxs in groups:
        if idxs.size < n_strata:
            v_bin = _tercile_bins(vol[idxs])
            l_bin = (
                _tercile_bins(liq[idxs]) if liq is not None else np.zeros(idxs.size, dtype=np.int64)
            )
        else:
            v_bin = _tercile_bins(vol[idxs])
            l_bin = (
                _tercile_bins(liq[idxs]) if liq is not None else np.zeros(idxs.size, dtype=np.int64)
            )
        strata[idxs] = (3 * v_bin + l_bin) if liq is not None else v_bin

    return strata, n_strata


def _weighted_cdf_quantile(
    scores: NDArray[np.float64],
    sessions: NDArray[np.integer[Any]],
    level: float,
    rho: float = _DEFAULT_RHO,
) -> float:
    """Cuantil de la CDF combinada ponderada por sesión (Dunn et al., 2023).

    Cada sesión ``u = 1..S`` recibe peso ``omega_u propto rho**(S - u)`` y cada
    fila dentro de la sesión ``u`` de tamaño ``n_u`` recibe ``omega_u / n_u``.
    Aplica la corrección de muestra finita ``min(1, level * (1 + 1 / S))``.
    """
    if not (0.0 < rho <= 1.0):
        raise ValueError(f"«rho» debe pertenecer a (0, 1]; se recibió {rho}.")
    order, split_indices = _group_by_session(sessions)
    score_groups = np.split(scores[order], split_indices[1:])
    n_sessions = len(score_groups)
    exponents = np.arange(n_sessions - 1, -1, -1, dtype=np.float64)
    session_weights = np.power(rho, exponents)
    session_weights /= float(np.sum(session_weights))

    row_scores_list: list[NDArray[np.float64]] = []
    row_weights_list: list[NDArray[np.float64]] = []
    for sw, grp in zip(session_weights, score_groups, strict=True):
        row_scores_list.append(grp)
        row_weights_list.append(np.full(grp.size, float(sw) / grp.size, dtype=np.float64))

    all_scores = np.concatenate(row_scores_list)
    all_weights = np.concatenate(row_weights_list)
    sort_idx = np.argsort(all_scores, kind="mergesort")
    sorted_scores = all_scores[sort_idx]
    cum_weights = np.cumsum(all_weights[sort_idx])
    cum_weights /= float(cum_weights[-1])

    adjusted_level = min(1.0, level * (1.0 + 1.0 / n_sessions))
    pos = int(np.searchsorted(cum_weights, adjusted_level - 1e-12, side="left"))
    pos = min(pos, sorted_scores.size - 1)
    return float(sorted_scores[pos])


def session_cdf_margin(
    lower: ArrayLike,
    upper: ArrayLike,
    target: ArrayLike,
    sessions: ArrayLike,
    coverage: float,
    *,
    rho: float = _DEFAULT_RHO,
) -> float:
    """Calcula el margen CQR mediante acumulación de CDF ponderada por sesión.

    Sustituye el cuantil de cuantiles por sesión por la CDF combinada ponderada
    por sesión con peso exponencial ``rho=0.985`` y corrección finita ``(1 + 1/S)``.
    """
    low = _validate_1d_float(lower, "lower")
    high = _validate_1d_float(upper, "upper")
    targ = _validate_1d_float(target, "target")
    sess = _validate_1d_int(sessions, "sessions")
    if not (low.size == high.size == targ.size == sess.size):
        raise ValueError("«lower», «upper», «target» y «sessions» deben tener la misma longitud.")
    cov = _validate_real_scalar(coverage, "coverage")
    if not (0.0 < cov < 1.0):
        raise ValueError(f"«coverage» debe estar en el intervalo abierto (0, 1); se recibió {cov}.")
    rho_val = _validate_real_scalar(rho, "rho")
    scores = np.maximum(low - targ, targ - high)
    return _weighted_cdf_quantile(scores, sess, cov, rho=rho_val)


def _format_es(value: float, decimals: int) -> str:
    """Formatea un número real con coma decimal evitando el signo negativo en cero."""
    formatted = f"{value:.{decimals}f}"
    if formatted.startswith("-") and float(formatted) == 0.0:
        formatted = formatted[1:]
    return formatted.replace(".", ",")


def _format_pct_es(value: float) -> str:
    """Formatea una proporción en porcentaje con un decimal y coma decimal."""
    return f"{_format_es(value * 100.0, 1)} %"


def lad_scale(prediction: ArrayLike, target: ArrayLike) -> float:
    """Calcula el factor de escala óptimo en norma L1 por el origen.

    Minimiza ``sum(|target_i - k * prediction_i|)`` sujeto a ``k >= 0``.
    """
    pred = _validate_1d_float(prediction, "prediction")
    targ = _validate_1d_float(target, "target")
    if pred.size != targ.size:
        raise ValueError(
            f"«prediction» ({pred.size}) y «target» ({targ.size}) deben tener la misma longitud."
        )

    nonzero = pred != 0.0
    if not np.any(nonzero):
        return 0.0

    pred_nz = pred[nonzero]
    targ_nz = targ[nonzero]
    ratios = targ_nz / pred_nz
    weights = np.abs(pred_nz)

    order = np.argsort(ratios, kind="mergesort")
    sorted_ratios = ratios[order]
    sorted_weights = weights[order]

    cumulative_weights = np.cumsum(sorted_weights)
    half_weight = 0.5 * cumulative_weights[-1]
    median_idx = int(np.searchsorted(cumulative_weights, half_weight, side="left"))
    median_idx = min(median_idx, sorted_ratios.size - 1)

    scale = float(sorted_ratios[median_idx])
    if not math.isfinite(scale):
        raise ValueError("El cociente óptimo target / prediction no es finito.")
    return max(0.0, scale)


def conformal_margin(
    lower: ArrayLike,
    upper: ArrayLike,
    target: ArrayLike,
    sessions: ArrayLike,
    coverage: float,
    *,
    pooling: str = "session_quantile",
    rho: float = _DEFAULT_RHO,
) -> float:
    """Calcula el margen de regresión cuantílica conformalizada por sesiones."""
    if pooling == "session_cdf":
        return session_cdf_margin(lower, upper, target, sessions, coverage, rho=rho)
    if pooling != "session_quantile":
        raise ValueError(
            f"«pooling» debe ser 'session_quantile' o 'session_cdf'; se recibió {pooling!r}."
        )

    low = _validate_1d_float(lower, "lower")
    high = _validate_1d_float(upper, "upper")
    targ = _validate_1d_float(target, "target")
    sess = _validate_1d_int(sessions, "sessions")

    if not (low.size == high.size == targ.size == sess.size):
        raise ValueError("«lower», «upper», «target» y «sessions» deben tener la misma longitud.")

    cov = _validate_real_scalar(coverage, "coverage")
    if not (0.0 < cov < 1.0):
        raise ValueError(f"«coverage» debe estar en el intervalo abierto (0, 1); se recibió {cov}.")

    scores = np.maximum(low - targ, targ - high)
    order, split_indices = _group_by_session(sess)
    groups = np.split(scores[order], split_indices[1:])

    session_summaries = np.array(
        [np.quantile(group, cov, method="higher") for group in groups],
        dtype=np.float64,
    )

    n_sessions = session_summaries.size
    adjusted_coverage = math.ceil((n_sessions + 1) * cov) / n_sessions
    level = min(1.0, adjusted_coverage)
    return float(np.quantile(session_summaries, level, method="higher"))


def recalibrate(
    calibration: Mapping[str, Any],
    coverage_levels: Sequence[Sequence[float]] = _DEFAULT_COVERAGE_LEVELS,
    *,
    pooling: str = "session_quantile",
    rho: float = _DEFAULT_RHO,
) -> dict[str, Any]:
    """Ajusta el factor de escala y los márgenes conformales en calibración."""
    cal = _validate_mapping(
        calibration,
        "calibration",
        ("target", "prediction", "sessions", "quantiles"),
    )
    target = _validate_1d_float(cal["target"], "calibration['target']")
    prediction = _validate_1d_float(cal["prediction"], "calibration['prediction']")
    sessions = _validate_1d_int(cal["sessions"], "calibration['sessions']")
    if not (target.size == prediction.size == sessions.size):
        raise ValueError(
            "«target», «prediction» y «sessions» en «calibration» deben tener la misma longitud."
        )
    quantiles = _validate_quantiles(cal["quantiles"], expected_rows=target.size)
    resolved_levels = _validate_coverage_levels(coverage_levels)

    scale = lad_scale(prediction, target)
    center = scale * prediction

    intervals: list[dict[str, Any]] = []
    for low_idx, low_q, high_idx, high_q in resolved_levels:
        recentered_lower, recentered_upper = _recenter_bounds(
            center,
            quantiles,
            low_idx,
            high_idx,
        )
        coverage = float(high_q - low_q)
        margin = conformal_margin(
            recentered_lower,
            recentered_upper,
            target,
            sessions,
            coverage,
            pooling=pooling,
            rho=rho,
        )
        intervals.append(
            {
                "lower_level": low_q,
                "upper_level": high_q,
                "coverage": coverage,
                "margin": margin,
            }
        )

    return {
        "scale": scale,
        "center": _SUPPORTED_CENTER,
        "intervals": intervals,
    }


def recalibrate_mondrian_cqr_r(
    calibration: Mapping[str, Any],
    coverage_levels: Sequence[Sequence[float]] = _DEFAULT_COVERAGE_LEVELS,
    *,
    rho: float = _DEFAULT_RHO,
    aci_gamma: float = _DEFAULT_ACI_GAMMA,
) -> dict[str, Any]:
    """Ajusta CQR-r asimétrico localmente normalizado con estratos de Mondrian y CDF por sesión.

    Calcula puntuaciones asimétricas normalizadas por escala local:
        ``E_lo = (q_low - y) / d_i``, ``E_hi = (y - q_high) / d_i``
    con ``d_i = max(q_high - q_low, 0.25 * sigma_res, 1e-4)``, dentro de estratos de
    Mondrian (``G = 9`` ``3x3 vol x liq`` para 80 %; ``G = 3`` ``vol`` para 95 %) y
    acumulación de CDF ponderada por sesión (``rho=0.985``, corrección ``1 + 1/S``).
    """
    cal = _validate_mapping(
        calibration,
        "calibration",
        ("target", "prediction", "sessions", "quantiles"),
    )
    target = _validate_1d_float(cal["target"], "calibration['target']")
    prediction = _validate_1d_float(cal["prediction"], "calibration['prediction']")
    sessions = _validate_1d_int(cal["sessions"], "calibration['sessions']")
    if not (target.size == prediction.size == sessions.size):
        raise ValueError(
            "«target», «prediction» y «sessions» en «calibration» deben tener la misma longitud."
        )
    quantiles = _validate_quantiles(cal["quantiles"], expected_rows=target.size)
    resolved_levels = _validate_coverage_levels(coverage_levels)
    rho_val = _validate_real_scalar(rho, "rho")
    gamma_val = _validate_real_scalar(aci_gamma, "aci_gamma")
    if not (0.0 < rho_val <= 1.0) or not (0.0 <= gamma_val <= 0.5):
        raise ValueError("Parámetros rho o aci_gamma fuera de rango.")

    vol = (
        _validate_1d_float(cal["volatility"], "calibration['volatility']")
        if cal.get("volatility") is not None
        else None
    )
    liq = (
        _validate_1d_float(cal["liquidity"], "calibration['liquidity']")
        if cal.get("liquidity") is not None
        else None
    )

    scale = lad_scale(prediction, target)
    center = scale * prediction

    intervals: list[dict[str, Any]] = []
    for low_idx, low_q, high_idx, high_q in resolved_levels:
        recentered_lower, recentered_upper = _recenter_bounds(center, quantiles, low_idx, high_idx)
        coverage = float(high_q - low_q)
        alpha = 1.0 - coverage
        tail_level = 1.0 - 0.5 * alpha

        denom = _local_scale_denominator(quantiles, low_idx, high_idx, vol)
        e_lo = (recentered_lower - target) / denom
        e_hi = (target - recentered_upper) / denom

        global_q_lo = _weighted_cdf_quantile(e_lo, sessions, tail_level, rho=rho_val)
        global_q_hi = _weighted_cdf_quantile(e_hi, sessions, tail_level, rho=rho_val)
        sym_margin = session_cdf_margin(
            recentered_lower, recentered_upper, target, sessions, coverage, rho=rho_val
        )

        strata, n_strata = assign_mondrian_strata(sessions, coverage, volatility=vol, liquidity=liq)
        strata_q_lo: dict[int, float] = {}
        strata_q_hi: dict[int, float] = {}
        for g in range(n_strata):
            mask = strata == g
            if int(np.sum(mask)) >= _MIN_STRATUM_ROWS:
                strata_q_lo[g] = _weighted_cdf_quantile(
                    e_lo[mask], sessions[mask], tail_level, rho=rho_val
                )
                strata_q_hi[g] = _weighted_cdf_quantile(
                    e_hi[mask], sessions[mask], tail_level, rho=rho_val
                )
            else:
                strata_q_lo[g] = global_q_lo
                strata_q_hi[g] = global_q_hi

        intervals.append(
            {
                "lower_level": low_q,
                "upper_level": high_q,
                "coverage": coverage,
                "margin": sym_margin,
                "method": "mondrian_asymmetric_cqr_r",
                "q_lo": global_q_lo,
                "q_hi": global_q_hi,
                "n_strata": n_strata,
                "strata_q_lo": {str(k): v for k, v in strata_q_lo.items()},
                "strata_q_hi": {str(k): v for k, v in strata_q_hi.items()},
                "rho": rho_val,
                "aci_gamma": gamma_val,
            }
        )

    return {
        "scale": scale,
        "center": _SUPPORTED_CENTER,
        "method": "mondrian_asymmetric_cqr_r",
        "rho": rho_val,
        "aci_gamma": gamma_val,
        "intervals": intervals,
    }


def causal_online_aci(
    lower: NDArray[np.float64],
    upper: NDArray[np.float64],
    denom: NDArray[np.float64],
    center: NDArray[np.float64],
    target: NDArray[np.float64],
    sessions: NDArray[np.integer[Any]],
    strata: NDArray[np.int64],
    n_strata: int,
    base_q_lo: Mapping[str, float],
    base_q_hi: Mapping[str, float],
    nominal: float,
    *,
    gamma: float = _DEFAULT_ACI_GAMMA,
    prediction_at: NDArray[np.integer[Any]] | None = None,
    matures_at: NDArray[np.integer[Any]] | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64], dict[str, Any]]:
    """Actualización ACI en línea estrictamente causal con barrera de madurez por estrato y cola.

    Para cada sesión ``t``, solo se incorporan errores de sesiones pasadas ``u`` cuyas
    etiquetas ya han madurado (``matures_at[u] <= prediction_at[t]``, o ``u < t`` si no se
    indican marcas temporales explícitas). Actualiza por estrato ``g`` y cola ``s in {lo, hi}``:
        ``alpha_{t+1,g,s} = clip(alpha_{t,g,s} + gamma * (alpha/2 - err_{t,g,s}), 0.001, 0.49)``.
    """
    alpha_target = 0.5 * (1.0 - nominal)
    alpha_lo = np.full(n_strata, alpha_target, dtype=np.float64)
    alpha_hi = np.full(n_strata, alpha_target, dtype=np.float64)

    order, split_indices = _group_by_session(sessions)
    session_groups = np.split(order, split_indices[1:])
    n_sessions = len(session_groups)

    sess_pred_ts = np.empty(n_sessions, dtype=np.int64)
    sess_mat_ts = np.empty(n_sessions, dtype=np.int64)
    for s_idx, idxs in enumerate(session_groups):
        if prediction_at is not None and matures_at is not None:
            sess_pred_ts[s_idx] = int(np.min(prediction_at[idxs]))
            sess_mat_ts[s_idx] = int(np.max(matures_at[idxs]))
        else:
            sess_pred_ts[s_idx] = s_idx
            sess_mat_ts[s_idx] = s_idx

    out_low = np.empty_like(lower)
    out_high = np.empty_like(upper)
    processed_mature: set[int] = set()
    realized_err_lo: dict[tuple[int, int], float] = {}
    realized_err_hi: dict[tuple[int, int], float] = {}

    for s_idx, idxs in enumerate(session_groups):
        curr_ts = sess_pred_ts[s_idx]
        # Incorpora únicamente sesiones cuyas etiquetas ya maduraron en curr_ts.
        for past_idx in range(s_idx):
            if past_idx not in processed_mature and sess_mat_ts[past_idx] <= curr_ts:
                processed_mature.add(past_idx)
                for g in range(n_strata):
                    key = (past_idx, g)
                    if key in realized_err_lo:
                        alpha_lo[g] = float(
                            np.clip(
                                alpha_lo[g] + gamma * (alpha_target - realized_err_lo[key]),
                                0.001,
                                0.49,
                            )
                        )
                        alpha_hi[g] = float(
                            np.clip(
                                alpha_hi[g] + gamma * (alpha_target - realized_err_hi[key]),
                                0.001,
                                0.49,
                            )
                        )

        g_rows = strata[idxs]
        q_lo_base = np.array([base_q_lo.get(str(int(g)), 0.0) for g in g_rows], dtype=np.float64)
        q_hi_base = np.array([base_q_hi.get(str(int(g)), 0.0) for g in g_rows], dtype=np.float64)
        # Escala adaptativa suave alrededor del cuantil base cuando alpha_t se desvía de alpha/2.
        delta_lo = (alpha_target - alpha_lo[g_rows]) / max(alpha_target, 1e-6)
        delta_hi = (alpha_target - alpha_hi[g_rows]) / max(alpha_target, 1e-6)
        eff_q_lo = q_lo_base + 0.5 * delta_lo * np.maximum(np.abs(q_lo_base), 0.25)
        eff_q_hi = q_hi_base + 0.5 * delta_hi * np.maximum(np.abs(q_hi_base), 0.25)

        s_low = np.minimum(center[idxs], lower[idxs] - eff_q_lo * denom[idxs])
        s_high = np.maximum(center[idxs], upper[idxs] + eff_q_hi * denom[idxs])
        out_low[idxs] = s_low
        out_high[idxs] = s_high

        y_s = target[idxs]
        miss_lo = (y_s < s_low).astype(np.float64)
        miss_hi = (y_s > s_high).astype(np.float64)
        for g in np.unique(g_rows):
            g_mask = g_rows == g
            realized_err_lo[(s_idx, int(g))] = float(np.mean(miss_lo[g_mask]))
            realized_err_hi[(s_idx, int(g))] = float(np.mean(miss_hi[g_mask]))

    return (
        out_low,
        out_high,
        {
            "final_alpha_lo": alpha_lo.tolist(),
            "final_alpha_hi": alpha_hi.tolist(),
            "matured_sessions_used": len(processed_mature),
        },
    )


def apply(
    calibrated: Mapping[str, Any],
    data: Mapping[str, Any],
    *,
    online_aci: bool = False,
) -> dict[str, Any]:
    """Aplica la recalibración aprendida a un nuevo conjunto de predicciones."""
    scale, parsed_intervals = _validate_calibrated(calibrated)
    dataset = _validate_mapping(data, "data", ("prediction", "quantiles"))
    prediction = _validate_1d_float(dataset["prediction"], "data['prediction']")
    quantiles = _validate_quantiles(dataset["quantiles"], expected_rows=prediction.size)

    vol = (
        _validate_1d_float(dataset["volatility"], "data['volatility']")
        if dataset.get("volatility") is not None
        else None
    )
    liq = (
        _validate_1d_float(dataset["liquidity"], "data['liquidity']")
        if dataset.get("liquidity") is not None
        else None
    )
    sessions = (
        _validate_1d_int(dataset["sessions"], "data['sessions']")
        if dataset.get("sessions") is not None
        else np.zeros(prediction.size, dtype=np.int64)
    )
    pred_at = (
        _validate_1d_int(dataset["prediction_at"], "data['prediction_at']")
        if dataset.get("prediction_at") is not None
        else None
    )
    mat_at = (
        _validate_1d_int(dataset["matures_at"], "data['matures_at']")
        if dataset.get("matures_at") is not None
        else None
    )

    scaled_prediction = scale * prediction
    applied_intervals: list[dict[str, Any]] = []
    for low_idx, low_q, high_idx, high_q, margin, raw_item in parsed_intervals:
        recentered_lower, recentered_upper = _recenter_bounds(
            scaled_prediction,
            quantiles,
            low_idx,
            high_idx,
        )
        coverage = float(high_q - low_q)
        if raw_item.get("method") == "mondrian_asymmetric_cqr_r":
            denom = _local_scale_denominator(quantiles, low_idx, high_idx, vol)
            strata, n_strata = assign_mondrian_strata(
                sessions, coverage, volatility=vol, liquidity=liq
            )
            strata_q_lo = raw_item.get("strata_q_lo") or {}
            strata_q_hi = raw_item.get("strata_q_hi") or {}
            default_lo = float(raw_item.get("q_lo", 0.0))
            default_hi = float(raw_item.get("q_hi", 0.0))

            if online_aci and dataset.get("target") is not None:
                target = _validate_1d_float(dataset["target"], "data['target']")
                low_arr, high_arr, aci_meta = causal_online_aci(
                    recentered_lower,
                    recentered_upper,
                    denom,
                    scaled_prediction,
                    target,
                    sessions,
                    strata,
                    n_strata,
                    strata_q_lo,
                    strata_q_hi,
                    coverage,
                    gamma=float(raw_item.get("aci_gamma", _DEFAULT_ACI_GAMMA)),
                    prediction_at=pred_at,
                    matures_at=mat_at,
                )
            else:
                q_lo_row = np.array(
                    [float(strata_q_lo.get(str(int(g)), default_lo)) for g in strata],
                    dtype=np.float64,
                )
                q_hi_row = np.array(
                    [float(strata_q_hi.get(str(int(g)), default_hi)) for g in strata],
                    dtype=np.float64,
                )
                low_arr = np.minimum(scaled_prediction, recentered_lower - q_lo_row * denom)
                high_arr = np.maximum(scaled_prediction, recentered_upper + q_hi_row * denom)
                aci_meta = None

            entry = {
                "lower_level": low_q,
                "upper_level": high_q,
                "coverage": coverage,
                "lower": low_arr,
                "upper": high_arr,
            }
            if aci_meta is not None:
                entry["aci"] = aci_meta
            applied_intervals.append(entry)
        else:
            applied_intervals.append(
                {
                    "lower_level": low_q,
                    "upper_level": high_q,
                    "coverage": coverage,
                    "lower": recentered_lower - margin,
                    "upper": recentered_upper + margin,
                }
            )

    # Garantiza monotonía entre intervalos anidados cuando usan CQR-r Mondrian.
    if calibrated.get("method") == "mondrian_asymmetric_cqr_r" and len(applied_intervals) >= 2:
        order_iv = sorted(
            range(len(applied_intervals)), key=lambda i: applied_intervals[i]["coverage"]
        )
        for prev_i, next_i in zip(order_iv[:-1], order_iv[1:], strict=True):
            applied_intervals[next_i]["lower"] = np.minimum(
                applied_intervals[next_i]["lower"], applied_intervals[prev_i]["lower"]
            )
            applied_intervals[next_i]["upper"] = np.maximum(
                applied_intervals[next_i]["upper"], applied_intervals[prev_i]["upper"]
            )

    return {
        "prediction": scaled_prediction,
        "intervals": applied_intervals,
    }


def winkler_score(
    lower: ArrayLike,
    upper: ArrayLike,
    target: ArrayLike,
    nominal: float,
) -> float:
    """Calcula la puntuación media de intervalos de Winkler para cobertura ``nominal``."""
    low = _validate_1d_float(lower, "lower")
    high = _validate_1d_float(upper, "upper")
    targ = _validate_1d_float(target, "target")
    alpha = 1.0 - _validate_real_scalar(nominal, "nominal")
    if not (0.0 < alpha < 1.0):
        raise ValueError("«nominal» debe pertenecer a (0, 1).")
    width = high - low
    below = np.maximum(low - targ, 0.0)
    above = np.maximum(targ - high, 0.0)
    return float(np.mean(width + (2.0 / alpha) * (below + above)))


def christoffersen_test(exceedances: Sequence[bool | int] | NDArray[Any]) -> dict[str, Any]:
    """Contraste LR_ind de independencia de Markov de Christoffersen (1998) con gl=1."""
    arr = np.asarray(exceedances, dtype=np.int64)
    if arr.ndim != 1 or arr.size < 2:
        return {"lr_ind": 0.0, "p_value": 1.0, "n00": 0, "n01": 0, "n10": 0, "n11": 0}
    prev_state = arr[:-1]
    next_state = arr[1:]
    n00 = int(np.sum((prev_state == 0) & (next_state == 0)))
    n01 = int(np.sum((prev_state == 0) & (next_state == 1)))
    n10 = int(np.sum((prev_state == 1) & (next_state == 0)))
    n11 = int(np.sum((prev_state == 1) & (next_state == 1)))

    n0 = n00 + n01
    n1 = n10 + n11
    total_ones = n01 + n11
    total_trans = n0 + n1
    if n0 == 0 or n1 == 0 or total_ones == 0 or total_ones == total_trans:
        return {
            "lr_ind": 0.0,
            "p_value": 1.0,
            "n00": n00,
            "n01": n01,
            "n10": n10,
            "n11": n11,
        }

    def _safe_ll(k1: int, k0: int) -> float:
        tot = k1 + k0
        if tot == 0 or k1 == 0 or k0 == 0:
            return 0.0
        p = k1 / float(tot)
        return k1 * math.log(p) + k0 * math.log(1.0 - p)

    ll_alt = _safe_ll(n01, n00) + _safe_ll(n11, n10)
    ll_null = _safe_ll(total_ones, n00 + n10)
    lr_ind = max(0.0, 2.0 * (ll_alt - ll_null))
    # Para chi-cuadrado con 1 grado de libertad, P(X >= x) = erfc(sqrt(x / 2)).
    p_value = float(math.erfc(math.sqrt(0.5 * lr_ind)))
    return {
        "lr_ind": float(lr_ind),
        "p_value": p_value,
        "n00": n00,
        "n01": n01,
        "n10": n10,
        "n11": n11,
    }


def _newey_west_se(values: NDArray[np.float64]) -> float:
    """Error típico HAC de Newey-West para una serie de coberturas por sesión."""
    n = int(values.size)
    if n < 2:
        return 0.0
    u = values - float(np.mean(values))
    l_lag = min(int(math.floor(4.0 * (n / 100.0) ** (2.0 / 9.0))), n - 1)
    v = float(np.dot(u, u)) / n
    for k in range(1, l_lag + 1):
        v += 2.0 * (1.0 - k / (l_lag + 1.0)) * float(np.dot(u[k:], u[:-k])) / n
    return math.sqrt(max(v, 0.0) / n)


def evaluate(
    calibrated: Mapping[str, Any],
    data: Mapping[str, Any],
    *,
    online_aci: bool = False,
) -> dict[str, Any]:
    """Evalúa las predicciones e intervalos recalibrados en un tramo independiente."""
    scale, parsed_intervals = _validate_calibrated(calibrated)
    dataset = _validate_mapping(
        data,
        "data",
        ("target", "prediction", "sessions", "quantiles"),
    )
    target = _validate_1d_float(dataset["target"], "data['target']")
    prediction = _validate_1d_float(dataset["prediction"], "data['prediction']")
    sessions = _validate_1d_int(dataset["sessions"], "data['sessions']")
    if not (target.size == prediction.size == sessions.size):
        raise ValueError(
            "«target», «prediction» y «sessions» en «data» deben tener la misma longitud."
        )
    quantiles = _validate_quantiles(dataset["quantiles"], expected_rows=target.size)

    vol = (
        _validate_1d_float(dataset["volatility"], "data['volatility']")
        if dataset.get("volatility") is not None
        else None
    )
    liq = (
        _validate_1d_float(dataset["liquidity"], "data['liquidity']")
        if dataset.get("liquidity") is not None
        else None
    )

    applied = apply(calibrated, data, online_aci=online_aci)
    scaled_prediction = applied["prediction"]

    mae_raw = float(np.mean(np.abs(target - prediction)))
    mae_scaled = float(np.mean(np.abs(target - scaled_prediction)))
    mae_zero = float(np.mean(np.abs(target)))
    raw_crossings = int(np.count_nonzero(np.any(np.diff(quantiles, axis=1) < 0.0, axis=1)))

    order, split_indices = _group_by_session(sessions)
    session_counts = np.diff(np.append(split_indices, target.size))

    interval_metrics: list[dict[str, Any]] = []
    for (low_idx, low_q, high_idx, high_q, _margin, _raw_item), applied_iv in zip(
        parsed_intervals,
        applied["intervals"],
        strict=True,
    ):
        raw_lower = quantiles[:, low_idx]
        raw_upper = quantiles[:, high_idx]
        rec_lower = applied_iv["lower"]
        rec_upper = applied_iv["upper"]
        nominal = float(high_q - low_q)
        alpha = 1.0 - nominal

        coverage_raw = float(np.mean((target >= raw_lower) & (target <= raw_upper)))
        width_raw = float(np.mean(raw_upper - raw_lower))

        covered = (target >= rec_lower) & (target <= rec_upper)
        coverage = float(np.mean(covered))
        width = float(np.mean(rec_upper - rec_lower))

        covered_sorted = covered[order].astype(np.float64)
        per_session_cov = np.add.reduceat(covered_sorted, split_indices) / session_counts

        lower_miss = float(np.mean(target < rec_lower))
        upper_miss = float(np.mean(target > rec_upper))
        session_exceed = (1.0 - per_session_cov) > alpha
        christoffersen = christoffersen_test(session_exceed)

        strata, n_strata = assign_mondrian_strata(sessions, nominal, volatility=vol, liquidity=liq)
        strata_cov: dict[str, float] = {}
        for g in range(n_strata):
            g_mask = strata == g
            if np.any(g_mask):
                strata_cov[str(g)] = float(np.mean(covered[g_mask]))
        worst_stratum = min(strata_cov.values()) if strata_cov else coverage

        interval_metrics.append(
            {
                "lower_level": low_q,
                "upper_level": high_q,
                "nominal": nominal,
                "coverage_raw": coverage_raw,
                "width_raw": width_raw,
                "coverage": coverage,
                "width": width,
                "winkler_raw": winkler_score(raw_lower, raw_upper, target, nominal),
                "winkler": winkler_score(rec_lower, rec_upper, target, nominal),
                "tail_balance": {
                    "lower_miss_rate": lower_miss,
                    "upper_miss_rate": upper_miss,
                    "asymmetry": abs(lower_miss - upper_miss),
                },
                "christoffersen": christoffersen,
                "worst_stratum_coverage": float(worst_stratum),
                "strata_coverage": strata_cov,
                "zero_crossings": int(np.count_nonzero(rec_lower > rec_upper)),
                "session_coverage": {
                    "min": float(np.min(per_session_cov)),
                    "median": float(np.median(per_session_cov)),
                    "max": float(np.max(per_session_cov)),
                    "mean": float(np.mean(per_session_cov)),
                    "se_nw": float(_newey_west_se(per_session_cov)),
                },
            }
        )

    return {
        "scale": scale,
        "mae_raw": mae_raw,
        "mae_scaled": mae_scaled,
        "mae_zero": mae_zero,
        "raw_quantile_crossings": raw_crossings,
        "intervals": interval_metrics,
    }


def markdown(evaluation: Mapping[str, Any], name: str) -> str:
    """Genera un resumen y una tabla Markdown en español a partir de la evaluación."""
    if not isinstance(name, str) or not name.strip():
        raise ValueError("«name» debe ser una cadena de texto no vacía.")
    if "\n" in name or "\r" in name:
        raise ValueError("«name» no puede contener saltos de línea.")
    clean_name = name.strip().replace("|", r"\|")

    ev = _validate_mapping(
        evaluation,
        "evaluation",
        ("scale", "mae_raw", "mae_scaled", "mae_zero", "intervals"),
    )
    scale = _validate_real_scalar(ev["scale"], "evaluation['scale']")
    mae_raw = _validate_real_scalar(ev["mae_raw"], "evaluation['mae_raw']")
    mae_scaled = _validate_real_scalar(ev["mae_scaled"], "evaluation['mae_scaled']")
    mae_zero = _validate_real_scalar(ev["mae_zero"], "evaluation['mae_zero']")
    if scale < 0.0 or mae_raw < 0.0 or mae_scaled < 0.0 or mae_zero < 0.0:
        raise ValueError("El factor de escala y los valores de MAE no pueden ser negativos.")

    intervals_raw = ev["intervals"]
    if isinstance(intervals_raw, (str, bytes)) or not isinstance(intervals_raw, Sequence):
        raise ValueError("«evaluation['intervals']» debe ser una secuencia no vacía.")
    if len(intervals_raw) == 0:
        raise ValueError("«evaluation['intervals']» no puede estar vacío.")

    summary_line = (
        f"Factor de escala: {_format_es(scale, 5)} | "
        f"MAE emitido: {_format_es(mae_raw, 5)} | "
        f"MAE escalado: {_format_es(mae_scaled, 5)} | "
        f"MAE cero: {_format_es(mae_zero, 5)}"
    )
    header_line = (
        "| Modelo | Nominal | Cobertura emitida | Cobertura recalibrada | "
        "Anchura emitida | Anchura recalibrada | Cobertura mínima por sesión |"
    )
    separator_line = "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"

    rows: list[str] = []
    for idx, entry in enumerate(intervals_raw):
        item = _validate_mapping(
            entry,
            f"evaluation['intervals'][{idx}]",
            (
                "nominal",
                "coverage_raw",
                "coverage",
                "width_raw",
                "width",
                "session_coverage",
            ),
        )
        nominal = _validate_real_scalar(
            item["nominal"],
            f"evaluation['intervals'][{idx}]['nominal']",
        )
        coverage_raw = _validate_real_scalar(
            item["coverage_raw"],
            f"evaluation['intervals'][{idx}]['coverage_raw']",
        )
        coverage = _validate_real_scalar(
            item["coverage"],
            f"evaluation['intervals'][{idx}]['coverage']",
        )
        width_raw = _validate_real_scalar(
            item["width_raw"],
            f"evaluation['intervals'][{idx}]['width_raw']",
        )
        width = _validate_real_scalar(
            item["width"],
            f"evaluation['intervals'][{idx}]['width']",
        )
        if not (0.0 < nominal < 1.0):
            raise ValueError(f"«evaluation['intervals'][{idx}]['nominal']» debe estar en (0, 1).")
        if not (0.0 <= coverage_raw <= 1.0) or not (0.0 <= coverage <= 1.0):
            raise ValueError(
                f"Las coberturas en evaluation['intervals'][{idx}] deben estar en [0, 1]."
            )

        session_cov = _validate_mapping(
            item["session_coverage"],
            f"evaluation['intervals'][{idx}]['session_coverage']",
            ("min",),
        )
        session_min = _validate_real_scalar(
            session_cov["min"],
            f"evaluation['intervals'][{idx}]['session_coverage']['min']",
        )
        if not (0.0 <= session_min <= 1.0):
            raise ValueError(
                f"La cobertura mínima por sesión en evaluation['intervals'][{idx}] "
                "debe estar en [0, 1]."
            )
        for extra_key in ("median", "max"):
            if extra_key in session_cov:
                extra_val = _validate_real_scalar(
                    session_cov[extra_key],
                    f"evaluation['intervals'][{idx}]['session_coverage']['{extra_key}']",
                )
                if not (0.0 <= extra_val <= 1.0):
                    raise ValueError(f"«session_coverage['{extra_key}']» debe estar en [0, 1].")

        rows.append(
            f"| {clean_name} "
            f"| {_format_pct_es(nominal)} "
            f"| {_format_pct_es(coverage_raw)} "
            f"| {_format_pct_es(coverage)} "
            f"| {_format_es(width_raw, 5)} "
            f"| {_format_es(width, 5)} "
            f"| {_format_pct_es(session_min)} |"
        )

    return "\n".join([summary_line, "", header_line, separator_line, *rows])


def _load_parquet_split(path: Path) -> dict[str, NDArray[Any]]:
    """Carga un archivo parquet de predicciones de campaña para recalibración."""
    import pyarrow.parquet as pq

    q_cols = [
        "quantile_0025",
        "quantile_0100",
        "quantile_0500",
        "quantile_0900",
        "quantile_0975",
    ]
    table = pq.read_table(path).sort_by(
        [("market", "ascending"), ("prediction_at", "ascending"), ("sample_id", "ascending")]
    )
    markets = table.column("market").to_pylist()
    instants = table.column("prediction_at").cast("int64").to_numpy()
    unique_keys: dict[tuple[str, int], int] = {}
    sess_ids = np.empty(len(instants), dtype=np.int64)
    for idx, (m, ts) in enumerate(zip(markets, instants.tolist(), strict=True)):
        key = (str(m), int(ts))
        if key not in unique_keys:
            unique_keys[key] = len(unique_keys)
        sess_ids[idx] = unique_keys[key]
    quantiles = np.column_stack([table.column(c).to_numpy().astype(np.float64) for c in q_cols])
    return {
        "target": table.column("target").to_numpy().astype(np.float64),
        "prediction": table.column("prediction").to_numpy().astype(np.float64),
        "sessions": sess_ids,
        "quantiles": quantiles,
        "prediction_at": instants,
    }


def main(argv: Sequence[str] | None = None) -> int:
    """Interfaz de línea de órdenes para recalibrar y evaluar archivos Parquet."""
    parser = argparse.ArgumentParser(
        prog="dgx_interval_calibration.py",
        description="Recalibración puntual L1 y de intervalos CQR-r Mondrian por sesión.",
    )
    parser.add_argument("--calibration", type=Path, required=True, help="Parquet de calibración.")
    parser.add_argument("--evaluation", type=Path, required=True, help="Parquet de evaluación.")
    parser.add_argument("--name", default="modelo", help="Nombre del modelo para la tabla.")
    parser.add_argument(
        "--method",
        choices=("mondrian_cqr_r", "symmetric"),
        default="mondrian_cqr_r",
        help="Método de calibración (por defecto: mondrian_cqr_r).",
    )
    parser.add_argument("--online-aci", action="store_true", help="Activar ACI causal en línea.")
    parser.add_argument("--output", type=Path, help="Ruta opcional para guardar JSON.")
    args = parser.parse_args(argv)

    try:
        cal_data = _load_parquet_split(args.calibration)
        eval_data = _load_parquet_split(args.evaluation)
        if args.method == "mondrian_cqr_r":
            cal_record = recalibrate_mondrian_cqr_r(cal_data)
        else:
            cal_record = recalibrate(cal_data, pooling="session_cdf")
        result = evaluate(cal_record, eval_data, online_aci=args.online_aci)
        md_text = markdown(result, args.name)
        if args.output is not None:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(
                json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                encoding="utf-8",
            )
    except (ValueError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(md_text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Motor SOTA de auto-ajuste determinista y control óptimo de ajuste para los 4 modelos Titans.

Diseñado para maximizar capacidad predictiva sin sobreajuste ni subajuste en las 4 familias
independientes (`titans_original`, `holographic_brain`, `mmarrs_titan`, `titans_cognitive_core`)
sobre NVIDIA RTX PRO 6000 Blackwell (`sm_120`) y CPU en modo FP32 estricto o BF16 AMP:

  1. `SearchSpaceSpec` + `TPEHyperbandAutoTuner`:
     - Búsqueda TPE determinista (cero dependencia Optuna) + poda ASHA / Successive Halving.
     - Busca `(lr, weight_decay, hidden_dim, router_lr_scale, modality_dropout, ema_decay,
       w_crps, w_sharpe, w_energy)` exclusivamente sobre validación purgada (bloqueo duro de
       `2024+` mediante `SealedTestViolationError`).
     - Registra el 100 % de los ensayos (completados, podados y fallidos) en un ledger determinista
       JSONL con huella SHA-256, calcula el recorte de multiplicidad de Bailey & López de Prado +
       `deflated_sharpe_ratio` (`granular_evaluator.py`) y ejecuta comprobación de acantilados de
       sensibilidad (`check_parameter_sensitivity_cliff`) para rechazar picos frágiles.
  2. `OptimalFitController`:
     - Parada temprana adaptativa suavizada probada en DGX (`smoothing=3`, `patience=5`, decaimiento
       automático de LR `0.5x` hasta 2 veces y promedio exacto de pesos Top-3 / Model Soup).
     - Diagnóstico dual por época (`underfitting` vs `healthy` vs `overfitting`) a partir de
       `(train_ic, val_ic, val_crps, update_weight_ratio)`.
  3. `shrink_and_perturb` (Ash & Adams, NeurIPS):
     - Rompe la pérdida de plasticidad a lo largo de 2000–2023 contrayendo normas con perturbación
       determinista de inicialización fresca.
  4. `build_sota_optimizer` + `MuonHybridOptimizer` + `ScheduleFreeAdamW`:
     - `adamw_fused` (con LR `3x` menor en routers MoE), `muon_hybrid` (ortogonalización
       Newton-Schulz de 5 iteraciones en matrices ocultas 2D + AdamW en 1D/embeddings/cabezas/
       routers, 100 % PyTorch nativo en GPU con cero sincronizaciones host) y `schedule_free_adamw`
       con interpolación train/eval.
  5. `rank_ensemble_predictions` + `evaluate_rank_ensemble`:
     - Ensamblado determinista por rangos de 3 semillas (`+0.002..+0.004` IC probado en DGX).
"""

from __future__ import annotations

import ctypes
import gzip
import hashlib
import inspect
import json
import math
import os
import struct
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
from scipy import stats
from torch import nn

from mars_titan.evaluation.granular_evaluator import EULER_GAMMA, deflated_sharpe_ratio
from mars_titan.evaluation.online_aggregator import average_ranks, rank_ic_vector

from .hardware_blackwell import BlackwellRuntimeConfig, build_optimizer
from .long_running_harness import validate_no_sealed_leakage

ParamKind = Literal["float", "log_float", "int", "categorical"]
FitRegime = Literal["underfitting", "healthy", "overfitting"]
RankEnsembleMethod = Literal["rank_zscore", "rank_uniform", "gaussian_rank"]

DEFAULT_SEARCH_PARAM_NAMES: tuple[str, ...] = (
    "lr",
    "weight_decay",
    "hidden_dim",
    "router_lr_scale",
    "modality_dropout",
    "ema_decay",
    "w_crps",
    "w_sharpe",
    "w_energy",
)

SOTA_OPTIMIZER_TYPES: tuple[str, ...] = (
    "adamw_fused",
    "muon_hybrid",
    "schedule_free_adamw",
)

_ROUTER_PARAM_TOKENS: tuple[str, ...] = (
    "router",
    "balance_bias",
    "halt_gate",
    "mix_gate",
)

_HEAD_OR_EMBED_TOKENS: tuple[str, ...] = (
    "embed",
    "alpha_head",
    "q_median",
    "q_deltas_lo",
    "q_deltas_hi",
    "tb_head",
    "turn_head",
    "vol_head",
    "epistemic_head",
    "factor_load",
)


class TrialPruned(Exception):
    """Excepción de control lanzada cuando ASHA poda un ensayo en un escalón intermedio."""

    def __init__(self, message: str = "trial_pruned", *, resource: int = 0) -> None:
        super().__init__(message)
        self.resource = int(resource)


def _json_sanitize(obj: Any) -> Any:
    """Convierte valores arbitrarios a JSON estricto RFC 8259 (NaN/Inf -> `None`)."""
    if obj is None or isinstance(obj, bool | str | int):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.ndarray):
        return _json_sanitize(obj.tolist())
    if isinstance(obj, torch.Tensor):
        if obj.numel() == 1:
            v = float(obj.detach().cpu().item())
            return v if math.isfinite(v) else None
        return _json_sanitize(obj.detach().cpu().tolist())
    if isinstance(obj, dict):
        return {str(k): _json_sanitize(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [_json_sanitize(v) for v in obj]
    if hasattr(obj, "item") and callable(obj.item):
        try:
            return _json_sanitize(obj.item())
        except Exception:
            pass
    return str(obj)


def _canonical_sha256(payload: Any) -> str:
    clean = _json_sanitize(payload)
    raw = json.dumps(clean, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def validate_purged_validation_split(
    train_years: Sequence[int],
    val_years: Sequence[int],
    *,
    sealed_test_start_year: int = 2024,
) -> None:
    """Valida orden temporal estricto (train < val) y bloqueo total de años `>= 2024`."""
    if not train_years or not val_years:
        raise ValueError("train_years y val_years no pueden estar vacíos")
    validate_no_sealed_leakage(train_years, sealed_test_start_year=sealed_test_start_year)
    validate_no_sealed_leakage(val_years, sealed_test_start_year=sealed_test_start_year)
    max_train = max(int(y) for y in train_years)
    min_val = min(int(y) for y in val_years)
    if max_train >= min_val:
        raise ValueError(
            f"Violación de orden cronológico / fuga temporal: max(train_years)={max_train} "
            f">= min(val_years)={min_val}"
        )


# ---------------------------------------------------------------------------
# 1. Espacio de búsqueda, TPE determinista + ASHA + multiplicidad + acantilados
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ParamSpec:
    """Definición validada de una dimensión del espacio de hiperparámetros."""

    name: str
    kind: ParamKind
    low: float | None = None
    high: float | None = None
    choices: tuple[Any, ...] | None = None

    def __post_init__(self) -> None:
        if not self.name or not self.name.strip():
            raise ValueError("ParamSpec.name no puede estar vacío")
        if self.kind not in ("float", "log_float", "int", "categorical"):
            raise ValueError(f"ParamSpec.kind inválido: {self.kind!r}")
        if self.kind == "categorical":
            if not self.choices or len(self.choices) < 2:
                raise ValueError(f"Parámetro categórico {self.name!r} requiere al menos 2 choices")
        else:
            if self.low is None or self.high is None:
                raise ValueError(f"Parámetro numérico {self.name!r} requiere low y high")
            if float(self.low) >= float(self.high):
                raise ValueError(
                    f"Parámetro {self.name!r}: low ({self.low}) debe ser < high ({self.high})"
                )
            if self.kind == "log_float" and float(self.low) <= 0.0:
                raise ValueError(f"Parámetro log_float {self.name!r} requiere low > 0")

    def to_unit(self, value: Any) -> float:
        """Proyecta un valor numérico del parámetro al intervalo normalizado `[0, 1]`."""
        if self.kind == "categorical":
            if not (self.choices is not None):
                raise RuntimeError("Invariant violation: self.choices is not None")
            idx = self.choices.index(value)
            return float(idx) / float(max(len(self.choices) - 1, 1))
        if not (self.low is not None and self.high is not None):
            raise RuntimeError(
                "Invariant violation: self.low is not None and self.high is not None"
            )
        val = float(value)
        if self.kind == "log_float":
            lo = math.log(float(self.low))
            hi = math.log(float(self.high))
            u = (math.log(max(val, float(self.low))) - lo) / (hi - lo)
        else:
            u = (val - float(self.low)) / (float(self.high) - float(self.low))
        return float(min(max(u, 0.0), 1.0))

    def from_unit(self, u: float) -> Any:
        """Invierte un escalar en `[0, 1]` al dominio tipado del parámetro."""
        uc = float(min(max(u, 0.0), 1.0))
        if self.kind == "categorical":
            if not (self.choices is not None):
                raise RuntimeError("Invariant violation: self.choices is not None")
            idx = int(round(uc * (len(self.choices) - 1)))
            return self.choices[min(max(idx, 0), len(self.choices) - 1)]
        if not (self.low is not None and self.high is not None):
            raise RuntimeError(
                "Invariant violation: self.low is not None and self.high is not None"
            )
        if self.kind == "log_float":
            lo = math.log(float(self.low))
            hi = math.log(float(self.high))
            return float(math.exp(lo + uc * (hi - lo)))
        if self.kind == "int":
            lo_i = int(round(self.low))
            hi_i = int(round(self.high))
            return int(min(max(round(lo_i + uc * (hi_i - lo_i)), lo_i), hi_i))
        return float(float(self.low) + uc * (float(self.high) - float(self.low)))

    def sample_random(self, rng: np.random.Generator) -> Any:
        """Muestreo uniforme determinista (en escala log para `log_float`)."""
        if self.kind == "categorical":
            if not (self.choices is not None):
                raise RuntimeError("Invariant violation: self.choices is not None")
            return self.choices[int(rng.integers(0, len(self.choices)))]
        if self.kind == "int":
            if not (self.low is not None and self.high is not None):
                raise RuntimeError(
                    "Invariant violation: self.low is not None and self.high is not None"
                )
            return int(rng.integers(int(round(self.low)), int(round(self.high)) + 1))
        return self.from_unit(float(rng.uniform(0.0, 1.0)))


@dataclass(frozen=True)
class SearchSpaceSpec:
    """Contrato inmutable del espacio de búsqueda para cualquiera de las familias Titans."""

    params: tuple[ParamSpec, ...]
    sealed_test_start_year: int = 2024
    simplex_constraints: tuple[tuple[tuple[str, ...], tuple[float, ...]], ...] = ()

    def __post_init__(self) -> None:
        if not self.params:
            raise ValueError("SearchSpaceSpec requiere al menos un ParamSpec")
        names = [p.name for p in self.params]
        if len(set(names)) != len(names):
            raise ValueError(f"Nombres de parámetros duplicados en SearchSpaceSpec: {names}")
        if self.sealed_test_start_year < 2001:
            raise ValueError("sealed_test_start_year debe ser >= 2001")

    @property
    def param_names(self) -> tuple[str, ...]:
        return tuple(p.name for p in self.params)

    def by_name(self, name: str) -> ParamSpec:
        for p in self.params:
            if p.name == name:
                return p
        raise KeyError(f"Parámetro desconocido {name!r}")

    def project_constraints(self, cand: Mapping[str, Any]) -> dict[str, Any]:
        out = dict(cand)
        for s_names, s_floors in self.simplex_constraints:
            fl = [float(f) for f in s_floors]
            slack = 1.0 - math.fsum(fl)
            excess = [max(0.0, float(out[nm]) - fl_j) for nm, fl_j in zip(s_names, fl, strict=True)]
            tot_ex = math.fsum(excess)
            if tot_ex > 1e-12:
                ws = [fl_j + slack * (ex / tot_ex) for fl_j, ex in zip(fl, excess, strict=True)]
            else:
                ws = [fl_j + slack / float(len(fl)) for fl_j in fl]
            ws[-1] = max(fl[-1], ws[-1] + (1.0 - math.fsum(ws)))
            for nm, wv in zip(s_names, ws, strict=True):
                out[nm] = float(wv)
        return out

    def sample_random(self, rng: np.random.Generator) -> dict[str, Any]:
        raw = {p.name: p.sample_random(rng) for p in self.params}
        return self.project_constraints(raw)

    def validate_params(self, params: Mapping[str, Any]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for p in self.params:
            if p.name not in params:
                raise ValueError(f"Falta el parámetro obligatorio {p.name!r}")
            val = params[p.name]
            if p.kind == "categorical":
                if not (p.choices is not None):
                    raise RuntimeError("Invariant violation: p.choices is not None")
                if val not in p.choices:
                    raise ValueError(f"{p.name}={val!r} fuera de choices={p.choices}")
                out[p.name] = val
            else:
                if not (p.low is not None and p.high is not None):
                    raise RuntimeError(
                        "Invariant violation: p.low is not None and p.high is not None"
                    )
                fv = float(val)
                if not math.isfinite(fv) or fv < float(p.low) - 1e-12 or fv > float(p.high) + 1e-12:
                    raise ValueError(f"{p.name}={val!r} fuera del rango [{p.low}, {p.high}]")
                out[p.name] = int(round(fv)) if p.kind == "int" else fv
        for s_names, s_floors in self.simplex_constraints:
            s_vals = [float(out[nm]) for nm in s_names]
            for nm, sv, sf in zip(s_names, s_vals, s_floors, strict=True):
                if not math.isfinite(sv) or sv < float(sf) - 1e-6:
                    raise ValueError(f"Simplex floor violated on {nm}={sv} < {sf}")
            if abs(math.fsum(s_vals) - 1.0) > 1e-5:
                raise ValueError(
                    f"Simplex unit-sum violated on {s_names}: sum={math.fsum(s_vals):.6f} != 1.0"
                )
        return out

    def to_dict(self) -> dict[str, Any]:
        return dict(
            sealed_test_start_year=self.sealed_test_start_year,
            params=[asdict(p) for p in self.params],
        )

    @classmethod
    def default_mmarrs_space(
        cls,
        *,
        sealed_test_start_year: int = 2024,
    ) -> SearchSpaceSpec:
        """Espacio canónico de 9 hiperparámetros para MMARRS-TITAN y las 4 familias Titans."""
        return cls(
            sealed_test_start_year=sealed_test_start_year,
            params=(
                ParamSpec("lr", "log_float", low=1e-4, high=5e-3),
                ParamSpec("weight_decay", "log_float", low=1e-5, high=2e-2),
                ParamSpec("hidden_dim", "categorical", choices=(64, 96, 128, 192, 256)),
                ParamSpec("router_lr_scale", "float", low=0.10, high=0.50),
                ParamSpec("modality_dropout", "float", low=0.0, high=0.30),
                ParamSpec("ema_decay", "float", low=0.95, high=0.999),
                ParamSpec("w_crps", "log_float", low=5.0, high=30.0),
                ParamSpec("w_sharpe", "log_float", low=0.05, high=1.0),
                ParamSpec("w_energy", "log_float", low=0.05, high=1.0),
            ),
        )

    @classmethod
    def v15_family_space(
        cls,
        family_id: str = "F5",
        *,
        sealed_test_start_year: int = 2024,
    ) -> SearchSpaceSpec:
        """Puente limpio hacia el espacio V15 Wave-3/4/SSA/HED para `F1..F5` (`d_base=64`)."""
        from mars_titan.v15.tier_b.v15_hpo_and_scaling_verifier import (
            build_v15_family_search_space,
        )

        v15_axes = build_v15_family_search_space(family_id)  # validates F1..F5 fail-closed
        converted: list[ParamSpec] = []
        simplex_blocks: list[tuple[tuple[str, ...], tuple[float, ...]]] = []
        for ax in v15_axes:
            if ax.kind == "simplex_block":
                fl_sum = math.fsum(ax.simplex_floors)
                slack = 1.0 - fl_sum
                for s_name, s_floor in zip(ax.simplex_names, ax.simplex_floors, strict=True):
                    converted.append(
                        ParamSpec(
                            s_name,
                            "float",
                            low=float(s_floor),
                            high=float(s_floor) + slack,
                        )
                    )
                simplex_blocks.append((tuple(ax.simplex_names), tuple(ax.simplex_floors)))
            elif ax.kind == "categorical":
                converted.append(ParamSpec(ax.name, "categorical", choices=ax.choices))
            elif ax.kind == "int":
                converted.append(ParamSpec(ax.name, "int", low=ax.low, high=ax.high))
            elif ax.kind == "log_float":
                converted.append(ParamSpec(ax.name, "log_float", low=ax.low, high=ax.high))
            else:
                converted.append(ParamSpec(ax.name, "float", low=ax.low, high=ax.high))
        return cls(
            sealed_test_start_year=sealed_test_start_year,
            params=tuple(converted),
            simplex_constraints=tuple(simplex_blocks),
        )


@dataclass
class TrialRecord:
    """Registro auditable de un ensayo (completado, podado o fallido)."""

    trial_id: int
    params: dict[str, Any]
    status: Literal["completed", "pruned", "failed"]
    score: float | None
    intermediate_scores: dict[int, float] = field(default_factory=dict)
    max_resource_reached: int = 0
    metrics: dict[str, Any] = field(default_factory=dict)
    returns: np.ndarray | None = None
    error: str | None = None
    config_sha256: str = ""

    def __post_init__(self) -> None:
        if not self.config_sha256:
            self.config_sha256 = _canonical_sha256(self.params)

    def to_audit_dict(self) -> dict[str, Any]:
        """Serialización JSON estricta para el ledger append-only de auditoría TFM."""
        ret_summary: dict[str, float] | None = None
        if self.returns is not None:
            r = np.asarray(self.returns, dtype=np.float64)
            r = r[np.isfinite(r)]
            if len(r) > 0:
                ret_summary = dict(
                    n_obs=int(len(r)),
                    mean=float(np.mean(r)),
                    std=float(np.std(r, ddof=1)) if len(r) > 1 else 0.0,
                )
        return _json_sanitize(
            dict(
                trial_id=self.trial_id,
                config_sha256=self.config_sha256,
                params=dict(self.params),
                status=self.status,
                score=self.score,
                intermediate_scores={
                    str(k): v for k, v in sorted(self.intermediate_scores.items())
                },
                max_resource_reached=self.max_resource_reached,
                metrics=dict(self.metrics),
                returns_summary=ret_summary,
                error=self.error,
            )
        )


class TrialContext:
    """Contexto pasado al objetivo para reportar puntuaciones intermedias y aplicar poda ASHA."""

    def __init__(
        self,
        tuner: TPEHyperbandAutoTuner,
        *,
        trial_id: int,
        rungs: tuple[int, ...],
        seed: int,
    ) -> None:
        self._tuner = tuner
        self.trial_id = int(trial_id)
        self.rungs = rungs
        self.max_resource = int(rungs[-1])
        self.seed = int(seed)
        self.intermediate_scores: dict[int, float] = {}
        self.max_resource_reached: int = 0

    def report(self, score: float, *, resource: int) -> bool:
        """Registra la puntuación en `resource` y devuelve `True` si ASHA ordena podar."""
        res_i = int(resource)
        val = float(score)
        self.intermediate_scores[res_i] = val
        self.max_resource_reached = max(self.max_resource_reached, res_i)
        return self._tuner._evaluate_asha_prune(self.trial_id, res_i, val)

    def check_prune(self, score: float, *, resource: int) -> None:
        """Registra la puntuación y lanza `TrialPruned` si ASHA descarta el ensayo."""
        if self.report(score, resource=resource):
            raise TrialPruned(
                f"ASHA pruned trial {self.trial_id} at resource={resource} (score={score:.6g})",
                resource=resource,
            )


def compute_multiplicity_haircut(
    scores: Sequence[float | None],
    *,
    n_total_trials: int,
) -> dict[str, float]:
    """Recorte de multiplicidad Bailey & López de Prado sobre todas las pruebas intentadas."""
    finite = np.asarray(
        [float(s) for s in scores if s is not None and math.isfinite(float(s))],
        dtype=np.float64,
    )
    if len(finite) == 0:
        return dict(
            best_score=float("nan"),
            score_std=0.0,
            expected_max_offset=0.0,
            haircut_score=float("nan"),
            n_total_trials=int(max(n_total_trials, 0)),
        )
    best_s = float(np.max(finite))
    n_eff = max(int(n_total_trials), len(finite), 1)
    score_std = float(np.std(finite, ddof=1)) if len(finite) > 1 else 0.0
    if n_eff <= 1 or score_std <= 1e-12:
        offset = 0.0
    else:
        z1 = float(stats.norm.ppf(1.0 - 1.0 / float(n_eff)))
        z2 = float(stats.norm.ppf(1.0 - 1.0 / (float(n_eff) * math.e)))
        offset = max(0.0, score_std * ((1.0 - EULER_GAMMA) * z1 + EULER_GAMMA * z2))
    return dict(
        best_score=best_s,
        score_std=score_std,
        expected_max_offset=offset,
        haircut_score=best_s - offset,
        n_total_trials=int(n_eff),
    )


def _extract_objective_score(raw: Any) -> float:
    if isinstance(raw, Mapping):
        return float(raw["score"])
    return float(raw)


def check_parameter_sensitivity_cliff(
    space: SearchSpaceSpec,
    center_params: Mapping[str, Any],
    objective_fn: Callable[[dict[str, Any]], Any],
    *,
    delta_frac: float = 0.15,
    max_drop_ratio: float = 0.35,
    max_mean_drop_ratio: float = 0.25,
    retention_ratio: float = 0.50,
    min_robustness_fraction: float = 0.60,
    boundary_tol: float = 0.05,
    include_joint_diagonals: bool = True,
) -> dict[str, Any]:
    """Auditoría de acantilados de sensibilidad (`ml4t-sensitivity-analysis`).

    Perturba cada parámetro individualmente (`±delta_frac` en espacio normalizado) y pares
    simultáneos en diagonal para distinguir mesetas amplias de picos frágiles sobreajustados.
    """
    center = space.validate_params(center_params)
    center_score = _extract_objective_score(objective_fn(dict(center)))
    scale_denom = max(abs(center_score), 1e-8)

    per_param: dict[str, dict[str, Any]] = {}
    all_neighbor_scores: list[float] = []
    cliff_params: list[str] = []
    boundary_params: list[str] = []
    numeric_specs: list[ParamSpec] = []

    for spec in space.params:
        neighbors: list[dict[str, Any]] = []
        if spec.kind == "categorical":
            if not (spec.choices is not None):
                raise RuntimeError("Invariant violation: spec.choices is not None")
            idx = spec.choices.index(center[spec.name])
            for adj in (idx - 1, idx + 1):
                if 0 <= adj < len(spec.choices):
                    cand = dict(center)
                    cand[spec.name] = spec.choices[adj]
                    neighbors.append(cand)
        else:
            numeric_specs.append(spec)
            u0 = spec.to_unit(center[spec.name])
            if u0 <= boundary_tol or u0 >= 1.0 - boundary_tol:
                boundary_params.append(spec.name)
            seen_vals: set[Any] = {center[spec.name]}
            for sign in (-1.0, 1.0):
                u_cand = float(min(max(u0 + sign * delta_frac, 0.0), 1.0))
                val_cand = spec.from_unit(u_cand)
                if spec.kind == "int" and val_cand == center[spec.name]:
                    if not (spec.low is not None and spec.high is not None):
                        raise RuntimeError(
                            "Invariant violation: spec.low is not None and spec.high is not None"
                        )
                    step_val = int(center[spec.name]) + (1 if sign > 0 else -1)
                    if int(round(spec.low)) <= step_val <= int(round(spec.high)):
                        val_cand = step_val
                if val_cand not in seen_vals:
                    seen_vals.add(val_cand)
                    cand = dict(center)
                    cand[spec.name] = val_cand
                    neighbors.append(cand)

        p_scores: list[float] = []
        for cand in neighbors:
            try:
                sc = _extract_objective_score(objective_fn(cand))
            except Exception:
                sc = float("nan")
            p_scores.append(sc)
            all_neighbor_scores.append(sc)

        finite_p = [s for s in p_scores if math.isfinite(s)]
        has_nonfinite = len(finite_p) < len(p_scores)
        if finite_p:
            min_p = float(min(finite_p))
            mean_p = float(np.mean(finite_p))
            max_drop = max(0.0, center_score - min_p)
            rel_drop = max_drop / scale_denom
        else:
            min_p = float("nan")
            mean_p = float("nan")
            max_drop = float("inf")
            rel_drop = float("inf")

        is_param_cliff = bool(has_nonfinite or rel_drop > max_drop_ratio)
        if is_param_cliff:
            cliff_params.append(spec.name)

        per_param[spec.name] = dict(
            center_value=center[spec.name],
            neighbor_scores=p_scores,
            min_neighbor_score=min_p,
            mean_neighbor_score=mean_p,
            max_relative_drop=rel_drop,
            is_cliff=is_param_cliff,
        )

    # Perturbaciones conjuntas de 2 parámetros (regla ml4t-sensitivity-analysis: no solo OAT)
    joint_scores: list[float] = []
    if include_joint_diagonals and len(numeric_specs) >= 2:
        n_diag = min(len(numeric_specs), 4)
        for i in range(n_diag):
            for j in range(i + 1, n_diag):
                sp_i, sp_j = numeric_specs[i], numeric_specs[j]
                ui, uj = sp_i.to_unit(center[sp_i.name]), sp_j.to_unit(center[sp_j.name])
                for sign in (-1.0, 1.0):
                    cand = dict(center)
                    cand[sp_i.name] = sp_i.from_unit(min(max(ui + sign * delta_frac, 0.0), 1.0))
                    cand[sp_j.name] = sp_j.from_unit(min(max(uj + sign * delta_frac, 0.0), 1.0))
                    same_i = cand[sp_i.name] == center[sp_i.name]
                    same_j = cand[sp_j.name] == center[sp_j.name]
                    if same_i and same_j:
                        continue
                    try:
                        sc = _extract_objective_score(objective_fn(cand))
                    except Exception:
                        sc = float("nan")
                    joint_scores.append(sc)
                    all_neighbor_scores.append(sc)

    finite_all = np.asarray([s for s in all_neighbor_scores if math.isfinite(s)], dtype=np.float64)
    if len(finite_all) > 0 and math.isfinite(center_score):
        mean_nb = float(np.mean(finite_all))
        min_nb = float(np.min(finite_all))
        std_nb = float(np.std(finite_all, ddof=1)) if len(finite_all) > 1 else 0.0
        max_rel_drop = max(0.0, center_score - min_nb) / scale_denom
        mean_rel_drop = max(0.0, center_score - mean_nb) / scale_denom
        if center_score > 0.0:
            threshold = retention_ratio * center_score
        else:
            threshold = center_score - abs(center_score) * (1.0 - retention_ratio)
        robustness_fraction = float(np.sum(finite_all >= threshold)) / float(
            max(len(all_neighbor_scores), 1)
        )
        plateau_score = 0.5 * center_score + 0.5 * mean_nb
    else:
        mean_nb = float("nan")
        min_nb = float("nan")
        std_nb = 0.0
        max_rel_drop = float("inf")
        mean_rel_drop = float("inf")
        robustness_fraction = 0.0
        plateau_score = float("-inf")

    is_cliff = bool(
        (not math.isfinite(center_score))
        or len(cliff_params) > 0
        or mean_rel_drop > max_mean_drop_ratio
        or robustness_fraction < min_robustness_fraction
    )

    return dict(
        center_params=center,
        center_score=center_score,
        n_neighbors=len(all_neighbor_scores),
        mean_neighbor_score=mean_nb,
        min_neighbor_score=min_nb,
        neighbor_std=std_nb,
        max_relative_drop=max_rel_drop,
        mean_relative_drop=mean_rel_drop,
        robustness_fraction=robustness_fraction,
        plateau_score=plateau_score,
        cliff_params=cliff_params,
        boundary_params=boundary_params,
        is_cliff=is_cliff,
        joint_scores=joint_scores,
        per_param=per_param,
    )


def _trunc_norm_pdf_1d(x: np.ndarray, centers: np.ndarray, bw: float) -> np.ndarray:
    """Matriz de densidades gaussianas truncadas en `[0, 1]` de forma `[K_cand, M_centers]`."""
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    z_hi = 0.5 * (1.0 + np.vectorize(math.erf)((1.0 - centers) / bw * inv_sqrt2))
    z_lo = 0.5 * (1.0 + np.vectorize(math.erf)((0.0 - centers) / bw * inv_sqrt2))
    norm_mass = np.maximum(z_hi - z_lo, 1e-6)
    diff = (x[:, None] - centers[None, :]) / bw
    pdf = np.exp(-0.5 * diff * diff) / (bw * math.sqrt(2.0 * math.pi))
    return pdf / norm_mass[None, :]


def _sample_trunc_norm_scalar(rng: np.random.Generator, mu: float, bw: float) -> float:
    for _ in range(8):
        cand = float(rng.normal(mu, bw))
        if 0.0 <= cand <= 1.0:
            return cand
    return float(min(max(mu, 0.0), 1.0))


def _kde_bandwidth(values: np.ndarray, *, n_dims: int = 1, consider_prior: bool = True) -> float:
    """Ancho de banda Scott multivariado con anclaje al prior (evita colapso prematuro)."""
    if len(values) < 2:
        return 0.25
    # Incluir punto medio del prior (0.5) al estilo Optuna `consider_prior=True` evita que
    # un clúster inicial estrecho colapse el ancho de banda antes de explorar el dominio.
    pts = np.append(values, 0.5) if consider_prior else values
    std = float(np.std(pts, ddof=1))
    scott_exp = -1.0 / float(max(n_dims, 1) + 4)
    bw = 1.06 * max(std, 0.08) * (float(len(values)) ** scott_exp)
    # Suelo adaptativo suave (más amplio al inicio, más fino conforme crecen observaciones)
    floor_bw = max(0.08, 0.22 / (1.0 + 0.08 * float(len(values))))
    return float(min(max(bw, floor_bw), 0.40))


class TPEHyperbandAutoTuner:
    """Auto-tuner TPE determinista (cero Optuna) + poda ASHA + auditoría DSR de multiplicidad."""

    def __init__(
        self,
        space: SearchSpaceSpec,
        *,
        min_resource: int = 1,
        max_resource: int = 9,
        reduction_factor: int = 3,
        n_startup_trials: int = 8,
        tpe_gamma: float = 0.25,
        n_ei_candidates: int = 48,
        exploration_beta: float = 1.5,
        min_trials_for_pruning: int | None = None,
        fidelity_pure_surrogate: bool = False,
        seed: int = 42,
    ) -> None:
        if min_resource < 1 or max_resource < min_resource:
            raise ValueError("Se requiere 1 <= min_resource <= max_resource")
        if reduction_factor < 2:
            raise ValueError("reduction_factor debe ser >= 2")
        if not (0.05 <= tpe_gamma <= 0.5):
            raise ValueError("tpe_gamma debe pertenecer a [0.05, 0.5]")
        if n_ei_candidates < 4:
            raise ValueError("n_ei_candidates debe ser >= 4")
        if exploration_beta < 0.0:
            raise ValueError("exploration_beta debe ser >= 0")

        self.space = space
        self.min_resource = int(min_resource)
        self.max_resource = int(max_resource)
        self.reduction_factor = int(reduction_factor)
        self.n_startup_trials = int(max(n_startup_trials, 2))
        self.tpe_gamma = float(tpe_gamma)
        self.n_ei_candidates = int(n_ei_candidates)
        self.exploration_beta = float(exploration_beta)
        self.min_trials_for_pruning = int(
            min_trials_for_pruning if min_trials_for_pruning is not None else reduction_factor
        )
        self.fidelity_pure_surrogate = bool(fidelity_pure_surrogate)
        self.seed = int(seed)
        self._rng = np.random.default_rng(self.seed)
        self._cliff_probe_evals: int = 0

        rungs: list[int] = []
        r = self.min_resource
        while r < self.max_resource:
            rungs.append(r)
            r *= self.reduction_factor
        if not rungs or rungs[-1] != self.max_resource:
            rungs.append(self.max_resource)
        self.rungs: tuple[int, ...] = tuple(rungs)
        self._rung_set: frozenset[int] = frozenset(self.rungs)

        self._ledger: list[TrialRecord] = []
        self._rung_scores: dict[int, list[float]] = {rk: [] for rk in self.rungs}
        self._startup_queue: list[dict[str, Any]] = self._build_stratified_startup()

    def _build_stratified_startup(self) -> list[dict[str, Any]]:
        """Genera un diseño inicial estratificado (LHS + balanceo categórico determinista)."""
        n = self.n_startup_trials
        columns: dict[str, list[Any]] = {}
        for spec in self.space.params:
            if spec.kind == "categorical":
                if not (spec.choices is not None):
                    raise RuntimeError("Invariant violation: spec.choices is not None")
                k = len(spec.choices)
                vals = [spec.choices[i % k] for i in range(n)]
                order = self._rng.permutation(n)
                columns[spec.name] = [vals[int(i)] for i in order]
            else:
                # Latin Hypercube estratificado en [0, 1]
                bins = (np.arange(n, dtype=np.float64) + self._rng.uniform(0.0, 1.0, size=n)) / n
                order = self._rng.permutation(n)
                columns[spec.name] = [spec.from_unit(float(bins[int(i)])) for i in order]
        return [
            self.space.project_constraints(
                {spec.name: columns[spec.name][i] for spec in self.space.params}
            )
            for i in range(n)
        ]

    @property
    def n_total_trials(self) -> int:
        """Número total honesto de ensayos (completados + podados + fallidos)."""
        return len(self._ledger)

    @property
    def ledger(self) -> tuple[TrialRecord, ...]:
        """Vista inmutable de todos los registros de ensayos."""
        return tuple(self._ledger)

    def get_trial(self, trial_id: int) -> TrialRecord | None:
        if 0 <= trial_id < len(self._ledger):
            return self._ledger[trial_id]
        return None

    def _evaluate_asha_prune(self, trial_id: int, resource: int, score: float) -> bool:
        del trial_id
        if not math.isfinite(score):
            return True
        # En ASHA solo se evalúa poda en los escalones geométricos declarados (`self.rungs`)
        if resource not in self._rung_set:
            return False
        if resource >= self.max_resource:
            self._rung_scores.setdefault(resource, []).append(score)
            return False
        bucket = self._rung_scores.setdefault(resource, [])
        bucket.append(score)
        if len(bucket) < self.min_trials_for_pruning:
            return False
        # Promover únicamente el 1 / reduction_factor superior del escalón
        keep_quantile = 1.0 - (1.0 / float(self.reduction_factor))
        threshold = float(np.quantile(np.asarray(bucket, dtype=np.float64), keep_quantile))
        return bool(score < threshold)

    def suggest(self) -> dict[str, Any]:
        """Propone la siguiente configuración mediante TPE multivariado determinista (BOHB)."""
        trial_idx = len(self._ledger)
        if trial_idx < len(self._startup_queue):
            return dict(self._startup_queue[trial_idx])

        # Recolectar ensayos con puntuación finita dando prioridad al presupuesto completo
        completed: list[tuple[float, dict[str, Any]]] = []
        pruned_or_partial: list[tuple[float, dict[str, Any]]] = []
        for rec in self._ledger:
            if rec.status == "completed" and rec.score is not None and math.isfinite(rec.score):
                completed.append((float(rec.score), rec.params))
            else:
                s = rec.score
                if s is None and rec.intermediate_scores:
                    s = rec.intermediate_scores[max(rec.intermediate_scores.keys())]
                if s is not None and math.isfinite(float(s)):
                    pruned_or_partial.append((float(s), rec.params))

        total_obs = len(completed) + len(pruned_or_partial)
        min_startup = max(self.n_startup_trials, 4)
        if self.fidelity_pure_surrogate:
            if len(completed) < min_startup:
                return self.space.sample_random(self._rng)
            completed.sort(key=lambda item: item[0], reverse=True)
            ranked = completed
            total_obs = len(ranked)
        else:
            if total_obs < min_startup:
                return self.space.sample_random(self._rng)
            completed.sort(key=lambda item: item[0], reverse=True)
            pruned_or_partial.sort(key=lambda item: item[0], reverse=True)
            ranked = completed + pruned_or_partial

        n_good = max(2, min(total_obs - 2, int(math.ceil(self.tpe_gamma * total_obs))))
        good_params = [p for _, p in ranked[:n_good]]
        bad_params = [p for _, p in ranked[n_good:]]

        n_cand = max(self.n_ei_candidates, 48)
        prior_w = 1.0
        cat_tau = 0.35  # probabilidad de exploración suave entre categorías en el núcleo conjunto

        # Precalcular anchos de banda por dimensión numérica
        num_specs = [sp for sp in self.space.params if sp.kind != "categorical"]
        cat_specs = [sp for sp in self.space.params if sp.kind == "categorical"]

        good_num = {
            sp.name: np.asarray([sp.to_unit(p[sp.name]) for p in good_params], dtype=np.float64)
            for sp in num_specs
        }
        bad_num = {
            sp.name: np.asarray([sp.to_unit(p[sp.name]) for p in bad_params], dtype=np.float64)
            for sp in num_specs
        }
        n_num = len(num_specs)
        bw_good = {
            sp.name: _kde_bandwidth(good_num[sp.name], n_dims=n_num, consider_prior=True)
            for sp in num_specs
        }
        bw_bad = {
            sp.name: _kde_bandwidth(bad_num[sp.name], n_dims=n_num, consider_prior=True)
            for sp in num_specs
        }

        # Muestrear candidatos desde la mezcla multivariada l(z) + prior uniforme
        p_prior = prior_w / (float(n_good) + prior_w)
        cand_dicts: list[dict[str, Any]] = []
        cand_units: dict[str, np.ndarray] = {
            sp.name: np.empty(n_cand, dtype=np.float64) for sp in num_specs
        }
        cand_cats: dict[str, list[Any]] = {sp.name: [] for sp in cat_specs}

        for c_i in range(n_cand):
            cand: dict[str, Any] = {}
            if float(self._rng.uniform(0.0, 1.0)) < p_prior:
                for sp in num_specs:
                    uv = float(self._rng.uniform(0.0, 1.0))
                    cand_units[sp.name][c_i] = uv
                    cand[sp.name] = sp.from_unit(uv)
                for sp in cat_specs:
                    if not (sp.choices is not None):
                        raise RuntimeError("Invariant violation: sp.choices is not None")
                    cv = sp.choices[int(self._rng.integers(0, len(sp.choices)))]
                    cand_cats[sp.name].append(cv)
                    cand[sp.name] = cv
            else:
                src_i = int(self._rng.integers(0, n_good))
                src_p = good_params[src_i]
                for sp in num_specs:
                    uv = _sample_trunc_norm_scalar(
                        self._rng, float(good_num[sp.name][src_i]), bw_good[sp.name]
                    )
                    cand_units[sp.name][c_i] = uv
                    cand[sp.name] = sp.from_unit(uv)
                for sp in cat_specs:
                    if not (sp.choices is not None):
                        raise RuntimeError("Invariant violation: sp.choices is not None")
                    if float(self._rng.uniform(0.0, 1.0)) < cat_tau:
                        cv = sp.choices[int(self._rng.integers(0, len(sp.choices)))]
                    else:
                        cv = src_p[sp.name]
                    cand_cats[sp.name].append(cv)
                    cand[sp.name] = cv
            cand_dicts.append(self.space.project_constraints(cand))

        # Evaluar log l(z) - log g(z) usando núcleo producto multivariado
        prior_density = 1.0
        for sp in cat_specs:
            if not (sp.choices is not None):
                raise RuntimeError("Invariant violation: sp.choices is not None")
            prior_density *= 1.0 / float(len(sp.choices))

        k_good = np.ones((n_cand, len(good_params)), dtype=np.float64)
        k_bad = np.ones((n_cand, len(bad_params)), dtype=np.float64)
        for sp in num_specs:
            k_good *= _trunc_norm_pdf_1d(cand_units[sp.name], good_num[sp.name], bw_good[sp.name])
            k_bad *= _trunc_norm_pdf_1d(cand_units[sp.name], bad_num[sp.name], bw_bad[sp.name])
        for sp in cat_specs:
            if not (sp.choices is not None):
                raise RuntimeError("Invariant violation: sp.choices is not None")
            k_ch = float(len(sp.choices))
            p_same = 1.0 - cat_tau + cat_tau / k_ch
            p_diff = cat_tau / k_ch
            c_arr = np.asarray(cand_cats[sp.name], dtype=object)[:, None]
            g_arr = np.asarray([p[sp.name] for p in good_params], dtype=object)[None, :]
            b_arr = np.asarray([p[sp.name] for p in bad_params], dtype=object)[None, :]
            k_good *= np.where(c_arr == g_arr, p_same, p_diff)
            k_bad *= np.where(c_arr == b_arr, p_same, p_diff)

        sum_good = np.sum(k_good, axis=1)
        sum_bad = np.sum(k_bad, axis=1)
        l_denom = float(len(good_params)) + prior_w
        g_denom = float(len(bad_params)) + prior_w
        l_pdf = (prior_w * prior_density + sum_good) / l_denom
        g_pdf = (prior_w * prior_density + sum_bad) / g_denom
        log_ei = np.log(np.maximum(l_pdf, 1e-18)) - np.log(np.maximum(g_pdf, 1e-18))
        # Bono UCB de densidad epistémica: evita bloqueo prematuro en ramas categóricas/locales
        # poco visitadas usando el conteo efectivo de vecinos ya calculado en el núcleo KDE.
        if self.exploration_beta > 0.0:
            local_n = sum_good + sum_bad
            log_ei = log_ei + self.exploration_beta / np.sqrt(1.0 + local_n)

        best_idx = int(np.argmax(log_ei))
        return cand_dicts[best_idx]

    def record_external_trial(
        self,
        params: Mapping[str, Any],
        *,
        score: float | None,
        status: Literal["completed", "pruned", "failed"] = "completed",
        returns: np.ndarray | None = None,
        metrics: Mapping[str, Any] | None = None,
        error: str | None = None,
    ) -> TrialRecord:
        """Registra manualmente un ensayo evaluado externamente (mantiene conteo honesto)."""
        valid_p = self.space.validate_params(params)
        rec = TrialRecord(
            trial_id=len(self._ledger),
            params=valid_p,
            status=status,
            score=float(score) if score is not None else None,
            max_resource_reached=self.max_resource if status == "completed" else 0,
            metrics=dict(metrics) if metrics else {},
            returns=np.asarray(returns, dtype=np.float64) if returns is not None else None,
            error=error,
        )
        self._ledger.append(rec)
        return rec

    def optimize(
        self,
        objective_fn: Callable[..., Any],
        *,
        n_trials: int,
        train_years: Sequence[int] | None = None,
        val_years: Sequence[int] | None = None,
    ) -> dict[str, Any]:
        """Ejecuta `n_trials` de búsqueda TPE+ASHA validando el sello `2024+` antes de iniciar."""
        if n_trials < 1:
            raise ValueError("n_trials debe ser >= 1")
        if train_years is not None and val_years is not None:
            validate_purged_validation_split(
                train_years,
                val_years,
                sealed_test_start_year=self.space.sealed_test_start_year,
            )
        elif val_years is not None:
            validate_no_sealed_leakage(
                val_years, sealed_test_start_year=self.space.sealed_test_start_year
            )
        elif train_years is not None:
            validate_no_sealed_leakage(
                train_years, sealed_test_start_year=self.space.sealed_test_start_year
            )

        sig = inspect.signature(objective_fn)
        accepts_ctx = len(sig.parameters) >= 2

        for _ in range(n_trials):
            trial_id = len(self._ledger)
            params = self.suggest()
            ctx = TrialContext(
                self,
                trial_id=trial_id,
                rungs=self.rungs,
                seed=self.seed + trial_id + 1,
            )
            try:
                raw = objective_fn(dict(params), ctx) if accepts_ctx else objective_fn(dict(params))
                if isinstance(raw, Mapping):
                    score = float(raw["score"])
                    rets_raw = raw.get("returns")
                    rets = np.asarray(rets_raw, dtype=np.float64) if rets_raw is not None else None
                    metrics = dict(raw.get("metrics") or {})
                else:
                    score = float(raw)
                    rets = None
                    metrics = {}
                status: Literal["completed", "pruned", "failed"] = (
                    "completed" if math.isfinite(score) else "failed"
                )
                rec = TrialRecord(
                    trial_id=trial_id,
                    params=params,
                    status=status,
                    score=score if math.isfinite(score) else None,
                    intermediate_scores=dict(ctx.intermediate_scores),
                    max_resource_reached=max(ctx.max_resource_reached, self.max_resource),
                    metrics=metrics,
                    returns=rets,
                    error=None if math.isfinite(score) else "non_finite_objective_score",
                )
            except TrialPruned as exc:
                last_score = (
                    ctx.intermediate_scores[max(ctx.intermediate_scores)]
                    if ctx.intermediate_scores
                    else None
                )
                valid_last = last_score is not None and math.isfinite(last_score)
                rec = TrialRecord(
                    trial_id=trial_id,
                    params=params,
                    status="pruned",
                    score=last_score if valid_last else None,
                    intermediate_scores=dict(ctx.intermediate_scores),
                    max_resource_reached=ctx.max_resource_reached,
                    error=str(exc),
                )
            except Exception as exc:
                rec = TrialRecord(
                    trial_id=trial_id,
                    params=params,
                    status="failed",
                    score=None,
                    intermediate_scores=dict(ctx.intermediate_scores),
                    max_resource_reached=ctx.max_resource_reached,
                    error=f"{type(exc).__name__}: {exc}",
                )
            self._ledger.append(rec)

        return self.summary()

    def _best_trial(self) -> TrialRecord | None:
        completed = [r for r in self._ledger if r.status == "completed" and r.score is not None]
        pool = completed if completed else [r for r in self._ledger if r.score is not None]
        if not pool:
            return None
        return max(pool, key=lambda r: float(r.score))  # type: ignore[arg-type]

    def summary(self) -> dict[str, Any]:
        """Genera el informe determinista de multiplicidad, DSR y mejor configuración."""
        n_total = len(self._ledger)
        n_completed = sum(1 for r in self._ledger if r.status == "completed")
        n_pruned = sum(1 for r in self._ledger if r.status == "pruned")
        n_failed = sum(1 for r in self._ledger if r.status == "failed")

        all_scores = [r.score for r in self._ledger]
        n_honest = max(n_total + self._cliff_probe_evals, 1)
        haircut = compute_multiplicity_haircut(all_scores, n_total_trials=n_honest)
        best = self._best_trial()

        if best is not None and best.returns is not None:
            best_arr = np.asarray(best.returns, dtype=np.float64)
            best_arr = best_arr[np.isfinite(best_arr)]
            best_len = int(best_arr.size)
            emp_sharpes: list[float] = []
            full_ret_cols: list[np.ndarray] = []
            for rec in self._ledger:
                if rec.returns is not None:
                    r_arr = np.asarray(rec.returns, dtype=np.float64)
                    r_arr = r_arr[np.isfinite(r_arr)]
                    if len(r_arr) >= 5:
                        if int(r_arr.size) >= best_len and best_len >= 5:
                            full_ret_cols.append(r_arr[:best_len])
                        sd_r = float(np.std(r_arr, ddof=1))
                        if sd_r > 1e-12:
                            emp_sharpes.append(float(np.mean(r_arr) / sd_r))
            n_eff_est = float(n_honest)
            if len(full_ret_cols) >= 2 and best_len >= 5:
                from mars_titan.v15.tier_b.v15_hpo_and_scaling_verifier import (
                    compute_effective_independent_trials,
                )

                ne_rep = compute_effective_independent_trials(np.stack(full_ret_cols, axis=1))
                extra_unaligned = max(0, n_honest - len(full_ret_cols))
                n_eff_est = min(
                    float(n_honest), float(ne_rep["n_eff_conservative"]) + float(extra_unaligned)
                )
            dsr_rep = deflated_sharpe_ratio(
                best.returns,
                n_trials=n_honest,
                trial_sharpes=emp_sharpes if len(emp_sharpes) >= 2 else None,
                trial_sharpes_annualized=False,
            )
            dsr_report: dict[str, Any] = dict(
                dsr_rep,
                from_returns=True,
                n_trials=n_honest,
                n_eff_trials=n_eff_est,
                n_cliff_probe_evals=self._cliff_probe_evals,
            )
        else:
            dsr_report = dict(
                sr_annual=0.0,
                sr_threshold=0.0,
                dsr=0.5,
                from_returns=False,
                n_trials=n_total + self._cliff_probe_evals,
                n_eff_trials=float(max(n_total + self._cliff_probe_evals, 1)),
                n_cliff_probe_evals=self._cliff_probe_evals,
            )

        best_raw = float(best.score) if (best is not None and best.score is not None) else None
        audit_rows = [r.to_audit_dict() for r in self._ledger]
        return dict(
            n_total_trials=n_total,
            n_completed=n_completed,
            n_pruned=n_pruned,
            n_failed=n_failed,
            rungs=list(self.rungs),
            best_trial_id=best.trial_id if best is not None else None,
            best_params=dict(best.params) if best is not None else None,
            best_raw_score=best_raw,
            score_std=haircut["score_std"],
            multiplicity_haircut_offset=haircut["expected_max_offset"],
            haircut_score=haircut["haircut_score"],
            dsr_report=dsr_report,
            ledger_sha256=_canonical_sha256(audit_rows),
        )

    def select_robust_best(
        self,
        objective_fn: Callable[[dict[str, Any]], Any],
        *,
        top_k_candidates: int = 5,
        delta_frac: float = 0.15,
        max_drop_ratio: float = 0.35,
        min_robustness_fraction: float = 0.60,
    ) -> dict[str, Any]:
        """Evalúa los mejores candidatos contra acantilados y rechaza picos frágiles."""
        completed = [r for r in self._ledger if r.status == "completed" and r.score is not None]
        if not completed:
            raise ValueError("No existen ensayos completados para selección robusta")
        ranked = sorted(completed, key=lambda r: float(r.score), reverse=True)  # type: ignore[arg-type]
        candidates = ranked[: max(1, int(top_k_candidates))]

        evaluations: list[tuple[TrialRecord, dict[str, Any]]] = []
        rejected_cliff_ids: list[int] = []
        for rec in candidates:
            sens = check_parameter_sensitivity_cliff(
                self.space,
                rec.params,
                objective_fn,
                delta_frac=delta_frac,
                max_drop_ratio=max_drop_ratio,
                min_robustness_fraction=min_robustness_fraction,
            )
            self._cliff_probe_evals += int(sens.get("n_perturbations", 0))
            evaluations.append((rec, sens))
            if sens["is_cliff"]:
                rejected_cliff_ids.append(rec.trial_id)

        non_cliff = [(r, s) for r, s in evaluations if not s["is_cliff"]]
        pool = non_cliff if non_cliff else evaluations
        chosen_rec, chosen_sens = max(pool, key=lambda item: float(item[1]["plateau_score"]))
        return dict(
            selected_trial_id=chosen_rec.trial_id,
            selected_params=dict(chosen_rec.params),
            selected_raw_score=float(chosen_rec.score),  # type: ignore[arg-type]
            selected_sensitivity=chosen_sens,
            rejected_cliff_trial_ids=rejected_cliff_ids,
            all_candidates_cliff=len(non_cliff) == 0,
            n_candidates_checked=len(evaluations),
        )

    def write_audit_ledger(
        self,
        path: str | Path,
        *,
        compress: bool | None = None,
    ) -> Path:
        """Escribe el ledger determinista en JSONL o `.jsonl.gz` atómico sin pérdida.

        Si `compress` es `None`, detecta automáticamente compresión gzip por sufijo `.gz`.
        Fija `filename=""` y `mtime=0` para que el archivo `.jsonl.gz` sea 100 % determinista
        byte-a-byte.
        """
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        use_gz = out_path.suffix == ".gz" if compress is None else bool(compress)
        tmp = out_path.with_name(f".{out_path.name}.tmp.{os.getpid()}")
        if use_gz:
            with (
                tmp.open("wb") as raw_fh,
                gzip.GzipFile(
                    filename="", mode="wb", fileobj=raw_fh, compresslevel=6, mtime=0
                ) as gz_fh,
            ):
                for rec in self._ledger:
                    line = (
                        json.dumps(rec.to_audit_dict(), sort_keys=True, separators=(",", ":"))
                        + "\n"
                    )
                    gz_fh.write(line.encode("utf-8"))
        else:
            with tmp.open("w", encoding="utf-8") as fh:
                for rec in self._ledger:
                    line = json.dumps(rec.to_audit_dict(), sort_keys=True, separators=(",", ":"))
                    fh.write(line + "\n")
        os.replace(tmp, out_path)
        return out_path


def append_audit_record(
    path: str | Path,
    record: TrialRecord | Mapping[str, Any],
    *,
    compress: bool | None = None,
) -> Path:
    """Añade un registro al ledger JSONL o `.jsonl.gz` (miembro gzip RFC 1952 concatenado)."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = record.to_audit_dict() if isinstance(record, TrialRecord) else _json_sanitize(record)
    line = json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n"

    if compress is None:
        if out_path.is_file() and out_path.stat().st_size >= 2:
            with out_path.open("rb") as rf:
                use_gz = rf.read(2) == b"\x1f\x8b"
        else:
            use_gz = out_path.suffix == ".gz"
    else:
        use_gz = bool(compress)

    if use_gz:
        with (
            out_path.open("ab") as raw_fh,
            gzip.GzipFile(
                filename="", mode="wb", fileobj=raw_fh, compresslevel=6, mtime=0
            ) as gz_fh,
        ):
            gz_fh.write(line.encode("utf-8"))
    else:
        with out_path.open("a", encoding="utf-8") as fh:
            fh.write(line)
    return out_path


def read_audit_ledger(path: str | Path) -> list[dict[str, Any]]:
    """Lee de forma transparente un ledger `.jsonl` o `.jsonl.gz` (detectando bytes mágicos)."""
    p = Path(path)
    if not p.is_file():
        return []
    with p.open("rb") as raw_fh:
        magic = raw_fh.read(2)
    is_gz = magic == b"\x1f\x8b"
    rows: list[dict[str, Any]] = []
    opener = gzip.open(p, "rt", encoding="utf-8") if is_gz else p.open("r", encoding="utf-8")
    with opener as fh:
        for line_no, raw in enumerate(fh, start=1):
            s = raw.strip()
            if not s:
                continue
            try:
                rows.append(json.loads(s))
            except json.JSONDecodeError as exc:
                raise ValueError(f"JSONL corrupto en {p} línea {line_no}: {exc}") from exc
    return rows


# ---------------------------------------------------------------------------
# 2. Controlador de ajuste óptimo (sin sobreajuste ni subajuste) + Top-3 Soup
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class OptimalFitConfig:
    """Contrato inmutable de parada adaptativa suavizada y diagnóstico dual de ajuste."""

    smoothing: int = 3
    patience: int = 5
    min_delta: float = 1e-4
    lr_decay_factor: float = 0.5
    max_lr_decays: int = 2
    top_k_soup: int = 3
    # Umbrales de subajuste (underfitting)
    underfit_train_ic_threshold: float = 0.015
    underfit_update_ratio_threshold: float = 5e-5
    auto_adjust_underfitting: bool = False
    underfit_lr_boost: float = 1.5
    max_underfit_boosts: int = 1
    # Umbrales de sobreajuste (overfitting)
    overfit_gap_threshold: float = 0.03
    overfit_crps_rise_ratio: float = 0.05
    overfit_wd_bump_patience: int = 2
    wd_bump_factor: float = 1.5
    max_weight_decay: float = 5e-2
    auto_bump_weight_decay: bool = True
    auto_restore_soup_on_stop: bool = True

    def __post_init__(self) -> None:
        if self.smoothing < 1:
            raise ValueError("smoothing debe ser >= 1")
        if self.patience < 1:
            raise ValueError("patience debe ser >= 1")
        if not (0.0 < self.lr_decay_factor < 1.0):
            raise ValueError("lr_decay_factor debe pertenecer a (0, 1)")
        if self.max_lr_decays < 0:
            raise ValueError("max_lr_decays debe ser >= 0")
        if self.top_k_soup < 1:
            raise ValueError("top_k_soup debe ser >= 1")
        if self.underfit_update_ratio_threshold <= 0.0:
            raise ValueError("underfit_update_ratio_threshold debe ser > 0")
        if self.overfit_gap_threshold <= 0.0:
            raise ValueError("overfit_gap_threshold debe ser > 0")
        if self.wd_bump_factor < 1.0:
            raise ValueError("wd_bump_factor debe ser >= 1.0")


@dataclass(frozen=True)
class FitEpochDecision:
    """Decisión estructurada por época emitida por `OptimalFitController`."""

    epoch: int
    regime: FitRegime
    train_ic: float
    val_ic: float
    smoothed_val_ic: float
    ic_gap: float
    val_crps: float | None
    update_weight_ratio: float | None
    improved: bool
    epochs_since_best: int
    lr_decayed: bool
    lr_decays_used: int
    wd_bumped: bool
    should_stop: bool
    soup_restored: bool
    recommended_actions: tuple[str, ...]
    reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _snapshot_state_dict_cpu(model: nn.Module) -> dict[str, torch.Tensor]:
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


class OptimalFitController:
    """Controlador de ajuste óptimo: parada suavizada, diagnóstico dual y Top-3 Model Soup."""

    def __init__(self, config: OptimalFitConfig | None = None) -> None:
        self.config = config or OptimalFitConfig()
        self._val_ic_history: list[float] = []
        self._train_ic_history: list[float] = []
        self._train_loss_history: list[float] = []
        self._decisions: list[FitEpochDecision] = []

        self.best_smoothed_val_ic: float = float("-inf")
        self.best_val_ic: float = float("-inf")
        self.best_val_crps: float | None = None
        self.epochs_since_best: int = 0
        self.lr_decays_used: int = 0
        self.underfit_boosts_used: int = 0
        self.overfit_streak: int = 0
        self.wd_bumps_used: int = 0

        # Lista ordenada descendentemente por val_ic: [(val_ic, epoch, state_dict_cpu), ...]
        self._top_checkpoints: list[tuple[float, int, dict[str, torch.Tensor]]] = []
        self._param_names: set[str] | None = None

    @property
    def history(self) -> tuple[FitEpochDecision, ...]:
        return tuple(self._decisions)

    @property
    def top_checkpoint_epochs(self) -> tuple[int, ...]:
        return tuple(ep for _, ep, _ in self._top_checkpoints)

    def _record_top_checkpoint(self, epoch: int, val_ic: float, model: nn.Module) -> None:
        if not math.isfinite(val_ic):
            return
        self._param_names = {name for name, _ in model.named_parameters()}
        k = self.config.top_k_soup
        if len(self._top_checkpoints) < k or val_ic > self._top_checkpoints[-1][0]:
            snap = _snapshot_state_dict_cpu(model)
            self._top_checkpoints.append((float(val_ic), int(epoch), snap))
            self._top_checkpoints.sort(key=lambda item: (item[0], -item[1]), reverse=True)
            if len(self._top_checkpoints) > k:
                self._top_checkpoints = self._top_checkpoints[:k]

    def build_model_soup_state_dict(self) -> dict[str, torch.Tensor]:
        """Construye el `state_dict` promedio exacto (Top-K Model Soup) solo sobre parámetros.

        Promedia únicamente las claves de `named_parameters()`; todos los buffers (memorias
        episódicas `slot_keys`/`proto_*`, `balance_bias`, contadores, máscaras) se copian
        intactos de la mejor época (#1) para jamás mezclar estados episódicos incompatibles.
        """
        if not self._top_checkpoints:
            raise RuntimeError("No hay checkpoints almacenados en OptimalFitController")
        n = len(self._top_checkpoints)
        best_sd = self._top_checkpoints[0][2]
        if n == 1:
            return {k: v.clone() for k, v in best_sd.items()}

        param_names = self._param_names
        averaged: dict[str, torch.Tensor] = {}
        for key, ref_t in best_sd.items():
            is_param = (key in param_names) if param_names is not None else True
            if is_param and ref_t.dtype.is_floating_point:
                acc = torch.zeros_like(ref_t, dtype=torch.float64)
                for _, _, sd in self._top_checkpoints:
                    acc.add_(sd[key].to(dtype=torch.float64))
                acc.div_(float(n))
                averaged[key] = acc.to(dtype=ref_t.dtype)
            else:
                # Todos los buffers (flotantes episódicos o enteros/bool) provienen de época #1
                averaged[key] = ref_t.clone()
        return averaged

    def restore_top_k_soup(self, model: nn.Module) -> dict[str, torch.Tensor]:
        """Carga el `state_dict` promediado Top-K en `model` y lo devuelve."""
        soup_sd = self.build_model_soup_state_dict()
        model.load_state_dict(soup_sd, strict=True)
        return soup_sd

    def _diagnose_regime(
        self,
        *,
        train_ic: float,
        val_ic: float,
        val_crps: float | None,
        train_loss: float | None,
        update_weight_ratio: float | None,
    ) -> tuple[FitRegime, list[str], list[str]]:
        c = self.config
        reasons: list[str] = []
        actions: list[str] = []
        ic_gap = train_ic - val_ic

        # 1) Comprobar señales de SOBREAJUSTE (overfitting)
        overfit_signals = 0
        if ic_gap >= c.overfit_gap_threshold and (
            val_ic < self.best_val_ic - c.min_delta or ic_gap >= 1.5 * c.overfit_gap_threshold
        ):
            overfit_signals += 1
            reasons.append(f"widening_ic_gap({ic_gap:.4f} >= {c.overfit_gap_threshold:.4f})")

        if (
            val_crps is not None
            and math.isfinite(val_crps)
            and self.best_val_crps is not None
            and val_crps > self.best_val_crps * (1.0 + c.overfit_crps_rise_ratio)
            and train_ic >= val_ic
        ):
            overfit_signals += 1
            reasons.append(f"rising_val_crps({val_crps:.5f} > {self.best_val_crps:.5f})")

        if (
            len(self._train_ic_history) >= 2
            and len(self._val_ic_history) >= 2
            and train_ic > self._train_ic_history[-1] + 0.003
            and val_ic < self._val_ic_history[-1] - 0.003
            and ic_gap >= 0.5 * c.overfit_gap_threshold
        ):
            overfit_signals += 1
            reasons.append("diverging_train_up_val_down")

        if overfit_signals > 0:
            actions.extend(["decay_lr", "bump_weight_decay", "early_stop_and_restore_top_k_soup"])
            return "overfitting", reasons, actions

        # 2) Comprobar señales de SUBAJUSTE (underfitting)
        low_train = train_ic < c.underfit_train_ic_threshold
        low_val = val_ic < c.underfit_train_ic_threshold
        tiny_updates = (
            update_weight_ratio is not None
            and math.isfinite(update_weight_ratio)
            and update_weight_ratio < c.underfit_update_ratio_threshold
        )
        loss_stagnant = (
            train_loss is not None
            and math.isfinite(train_loss)
            and len(self._train_loss_history) >= 2
            and train_loss >= self._train_loss_history[-1] - 1e-4
            and train_loss >= self._train_loss_history[-2] - 1e-4
        )
        ic_stagnant_low = (
            len(self._train_ic_history) >= 2
            and low_train
            and all(v < c.underfit_train_ic_threshold for v in self._train_ic_history[-2:])
        )

        if low_train and low_val and (tiny_updates or loss_stagnant or ic_stagnant_low):
            if tiny_updates:
                reasons.append(
                    f"tiny_update_weight_ratio({update_weight_ratio:.2e} < "
                    f"{c.underfit_update_ratio_threshold:.2e})"
                )
            if loss_stagnant:
                reasons.append("stagnant_high_train_loss")
            if ic_stagnant_low:
                reasons.append(f"persistently_low_train_ic({train_ic:.4f})")
            actions.extend(
                ["increase_lr", "relax_modality_dropout", "shrink_and_perturb_warm_restart"]
            )
            return "underfitting", reasons, actions

        reasons.append("balanced_generalization_and_updates")
        return "healthy", reasons, actions

    def step(
        self,
        *,
        epoch: int,
        train_ic: float,
        val_ic: float,
        val_crps: float | None = None,
        train_loss: float | None = None,
        update_weight_ratio: float | None = None,
        model: nn.Module | None = None,
        optimizer: torch.optim.Optimizer | None = None,
    ) -> FitEpochDecision:
        """Evalúa una época, actualiza Top-K Soup, aplica decaimiento/WD y decide parada."""
        c = self.config
        tr_ic = float(train_ic)
        va_ic = float(val_ic)
        crps_v = float(val_crps) if (val_crps is not None and math.isfinite(val_crps)) else None
        loss_v = (
            float(train_loss) if (train_loss is not None and math.isfinite(train_loss)) else None
        )
        upd_v = (
            float(update_weight_ratio)
            if (update_weight_ratio is not None and math.isfinite(update_weight_ratio))
            else None
        )

        # 1) Diagnóstico dual ANTES de mutar best_val_ic / best_val_crps
        regime, reasons, actions = self._diagnose_regime(
            train_ic=tr_ic,
            val_ic=va_ic,
            val_crps=crps_v,
            train_loss=loss_v,
            update_weight_ratio=upd_v,
        )

        # 2) Historial suavizado de val_ic (ventana rodante de tamaño `smoothing`)
        if math.isfinite(va_ic):
            self._val_ic_history.append(va_ic)
            window = self._val_ic_history[-c.smoothing :]
            smoothed = float(sum(window) / len(window))
            if va_ic > self.best_val_ic:
                self.best_val_ic = va_ic
        else:
            smoothed = float("nan")

        if math.isfinite(tr_ic):
            self._train_ic_history.append(tr_ic)
        if loss_v is not None:
            self._train_loss_history.append(loss_v)
        if crps_v is not None and (self.best_val_crps is None or crps_v < self.best_val_crps):
            self.best_val_crps = crps_v

        if model is not None and math.isfinite(va_ic):
            self._record_top_checkpoint(epoch, va_ic, model)

        # 3) Control de mejora sobre `smoothed_val_ic`
        improved = bool(
            math.isfinite(smoothed) and smoothed > self.best_smoothed_val_ic + c.min_delta
        )
        if improved:
            self.best_smoothed_val_ic = smoothed
            self.epochs_since_best = 0
        else:
            self.epochs_since_best += 1

        # 4) Respuesta adaptativa al régimen (subajuste / sobreajuste)
        wd_bumped = False
        if regime == "overfitting":
            self.overfit_streak += 1
            if (
                c.auto_bump_weight_decay
                and optimizer is not None
                and self.overfit_streak >= c.overfit_wd_bump_patience
                and self.overfit_streak % c.overfit_wd_bump_patience == 0
            ):
                for group in optimizer.param_groups:
                    cur_wd = float(group.get("weight_decay", 0.0))
                    if cur_wd > 0.0:
                        new_wd = min(cur_wd * c.wd_bump_factor, c.max_weight_decay)
                        if new_wd > cur_wd:
                            group["weight_decay"] = new_wd
                            wd_bumped = True
                if wd_bumped:
                    self.wd_bumps_used += 1
        else:
            self.overfit_streak = 0

        if (
            regime == "underfitting"
            and c.auto_adjust_underfitting
            and optimizer is not None
            and self.underfit_boosts_used < c.max_underfit_boosts
        ):
            for group in optimizer.param_groups:
                group["lr"] = float(group["lr"]) * c.underfit_lr_boost
            self.underfit_boosts_used += 1

        # 5) Parada adaptativa suavizada: decay de LR `0.5x` hasta `max_lr_decays` veces -> stop
        lr_decayed = False
        should_stop = False
        soup_restored = False
        if self.epochs_since_best >= c.patience:
            if self.lr_decays_used < c.max_lr_decays:
                if optimizer is not None:
                    for group in optimizer.param_groups:
                        group["lr"] = float(group["lr"]) * c.lr_decay_factor
                self.lr_decays_used += 1
                self.epochs_since_best = 0
                lr_decayed = True
            else:
                should_stop = True
                if c.auto_restore_soup_on_stop and model is not None and self._top_checkpoints:
                    self.restore_top_k_soup(model)
                    soup_restored = True

        decision = FitEpochDecision(
            epoch=int(epoch),
            regime=regime,
            train_ic=tr_ic,
            val_ic=va_ic,
            smoothed_val_ic=smoothed,
            ic_gap=tr_ic - va_ic,
            val_crps=crps_v,
            update_weight_ratio=upd_v,
            improved=improved,
            epochs_since_best=self.epochs_since_best,
            lr_decayed=lr_decayed,
            lr_decays_used=self.lr_decays_used,
            wd_bumped=wd_bumped,
            should_stop=should_stop,
            soup_restored=soup_restored,
            recommended_actions=tuple(actions),
            reasons=tuple(reasons),
        )
        self._decisions.append(decision)
        return decision


# ---------------------------------------------------------------------------
# 3. Shrink-and-Perturb (Ash & Adams, NeurIPS) para romper pérdida de plasticidad
# ---------------------------------------------------------------------------


def _stable_calc_dtype(dtype: torch.dtype) -> torch.dtype:
    """Promociona FP16/BF16 a FP32 para estabilidad numérica preservando FP32 y FP64."""
    return torch.float64 if dtype == torch.float64 else torch.float32


@torch.no_grad()
def shrink_and_perturb(
    model: nn.Module,
    *,
    shrink: float = 0.8,
    perturb: float = 0.02,
    seed: int = 42,
    preserve_norm_scales: bool = True,
) -> dict[str, Any]:
    """Aplica Shrink-and-Perturb determinista (`theta <- shrink*theta + perturb*theta_init`).

    Preserva la escala unitaria de capas de normalización (`LayerNorm`/`RMSNorm`/`BatchNorm`)
    cuando `preserve_norm_scales=True` y contrae todos los pesos de proyección con ruido fresco
    escalado a `1/sqrt(fan_in)` para restaurar plasticidad en entrenamientos multi-década.
    """
    if not (0.0 < shrink <= 1.0):
        raise ValueError("shrink debe pertenecer a (0, 1]")
    if perturb < 0.0:
        raise ValueError("perturb debe ser >= 0")

    # V15 F2 sphere-manifold guard (before parameter loop -> zero in-loop syncs!)
    from mars_titan.v15.tier_b.intra_family_deep_coupling import (
        collect_v15_sphere_manifold_param_ids,
    )

    sphere_ids = collect_v15_sphere_manifold_param_ids(model)
    if sphere_ids:
        raise ValueError(
            "F2_SPHERE_MANIFOLD_VIOLATION: Euclidean shrink_and_perturb is FORBIDDEN on "
            f"F2 complex-phase sphere-manifold models ({len(sphere_ids)} protected params); "
            "Euclidean contraction/noise breaks unit-circle ||z_k||_2 == 1.0."
        )

    sq_before_by_dev: dict[torch.device, torch.Tensor] = {}
    sq_after_by_dev: dict[torch.device, torch.Tensor] = {}
    finite_by_dev: dict[torch.device, torch.Tensor] = {}
    n_updated = 0

    for idx, (name, param) in enumerate(model.named_parameters()):
        if not param.requires_grad or not param.dtype.is_floating_point or param.numel() == 0:
            continue
        dev = param.device
        calc_dt = _stable_calc_dtype(param.dtype)
        p_f = param.detach().to(dtype=calc_dt)
        sq_b = (p_f * p_f).sum().to(dtype=torch.float64)
        if dev not in sq_before_by_dev:
            sq_before_by_dev[dev] = sq_b
            sq_after_by_dev[dev] = torch.zeros((), device=dev, dtype=torch.float64)
            finite_by_dev[dev] = torch.ones((), device=dev, dtype=torch.bool)
        else:
            sq_before_by_dev[dev] = sq_before_by_dev[dev] + sq_b

        is_norm_weight = (
            preserve_norm_scales
            and param.ndim == 1
            and "norm" in name.lower()
            and not name.endswith(".bias")
        )
        if is_norm_weight:
            # Contraer suavemente hacia identidad (1.0) para no amortiguar activaciones
            p_new = p_f * float(shrink) + (1.0 - float(shrink))
        else:
            p_new = p_f * float(shrink)
            if perturb > 0.0 and not name.endswith(".bias"):
                if param.ndim >= 2:
                    fan_in = int(param.shape[1])
                elif param.ndim == 1:
                    fan_in = int(param.shape[0])
                else:
                    fan_in = 1
                init_std = 1.0 / math.sqrt(max(fan_in, 1))
                gen = torch.Generator(device=dev)
                gen.manual_seed(int(seed) * 1_000_003 + idx)
                noise = torch.randn(param.shape, generator=gen, device=dev, dtype=calc_dt)
                p_new = p_new + (float(perturb) * init_std) * noise

        param.copy_(p_new.to(dtype=param.dtype))
        p_after = param.detach().to(dtype=calc_dt)
        finite_by_dev[dev] = finite_by_dev[dev] & torch.isfinite(p_after).all()
        sq_after_by_dev[dev] = sq_after_by_dev[dev] + (p_after * p_after).sum().to(
            dtype=torch.float64
        )
        n_updated += 1

    # Sincronización única por dispositivo (mata las ~450 pausas .cpu().item() por llamada)
    sq_before = 0.0
    sq_after = 0.0
    all_finite = True
    if sq_before_by_dev:
        devs = list(sq_before_by_dev.keys())
        primary = devs[0]
        total_sq_b = sum(
            (sq_before_by_dev[d].to(device=primary) for d in devs[1:]),
            sq_before_by_dev[primary],
        )
        total_sq_a = sum(
            (sq_after_by_dev[d].to(device=primary) for d in devs[1:]),
            sq_after_by_dev[primary],
        )
        total_fin = (
            torch.stack([finite_by_dev[d].to(device=primary) for d in devs])
            .all()
            .to(dtype=torch.float64)
        )
        synced = torch.stack([total_sq_b, total_sq_a, total_fin]).cpu().tolist()
        sq_before = float(synced[0])
        sq_after = float(synced[1])
        all_finite = bool(synced[2] > 0.5)

    norm_before = math.sqrt(max(sq_before, 0.0))
    norm_after = math.sqrt(max(sq_after, 0.0))
    return dict(
        norm_before=norm_before,
        norm_after=norm_after,
        norm_ratio=norm_after / max(norm_before, 1e-12),
        n_tensors_updated=n_updated,
        all_finite=all_finite,
        shrink=float(shrink),
        perturb=float(perturb),
        seed=int(seed),
    )


# ---------------------------------------------------------------------------
# 4. Optimizadores SOTA: Muon (Newton-Schulz 5-iter) + Schedule-Free AdamW + Factory
# ---------------------------------------------------------------------------


# Exact FP64 Remez-minimax 5-step Polar Express odd quintic coefficients (Amsel et al. 2025,
# arXiv:2505.16932) for spectral interval [1e-2, 1.0] with safety=1.01 on steps 0..3:
# verified max_{s in [1e-2, 1.0]} |p_5(s) - 1.0| = 2.330881e-06 in IEEE FP64!
POLAR_EXPRESS_FP32_COEFFS_L1E2: tuple[tuple[float, float, float], ...] = (
    (8.0132361510, -22.9257569670, 16.5994147707),
    (3.6070243534, -2.6485983006, 0.5119242361),
    (2.6536277469, -1.9392331504, 0.4350392079),
    (1.9496468776, -1.3174311955, 0.3717113985),
    (1.8779224261, -1.2556274155, 0.3777043808),
)


def _resolve_newtonschulz5_coeffs(
    steps: int,
    *,
    use_polar_express: bool,
) -> list[tuple[float, float, float]]:
    if use_polar_express:
        pe = POLAR_EXPRESS_FP32_COEFFS_L1E2
        return [pe[k] if k < len(pe) else pe[-1] for k in range(steps)]
    if steps == 1:
        # Monotone quintic Newton-Schulz p(s) = (15/8)s - (5/4)s^3 + (3/8)s^5 maps [0, 1] -> [0, 1]
        return [(1.875, -1.25, 0.375)]
    # CX-08b/c: Standard (3.4445, -4.7750, 2.0315) peaks at max_{s in [0,1.203]} q(s) = 1.202373
    # (at s* = 0.554529). Folding 1/1.2040 pre-scaling into a final monotone quintic NS
    # polishing step guarantees sigma_max <= 1.0 strictly across ALL steps >= 2 (even under FP32
    # baddbmm rounding, 0 extra bmm).
    ns5_peak = 1.2040
    ns5_p3 = ns5_peak * ns5_peak * ns5_peak
    ns5_p5 = ns5_p3 * ns5_peak * ns5_peak
    return [(3.4445, -4.7750, 2.0315)] * (steps - 1) + [
        (1.875 / ns5_peak, -1.25 / ns5_p3, 0.375 / ns5_p5)
    ]


_NS5_SCRATCH_CACHE: dict[tuple[str, int, torch.dtype], torch.Tensor] = {}


def clear_ns5_workspace_cache() -> None:
    """Release temporary NS-5 scratch slabs so persistent VRAM after `opt.step()` is `+0 B`."""
    _NS5_SCRATCH_CACHE.clear()


def _borrow_ns5_workspace(
    *,
    device: torch.device,
    dtype: torch.dtype,
    k_buf: int,
    m_dim: int,
    n_dim: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Wave-5 W5-PERF-04 (M4): single reusable 3-slot ping-pong NS-5 scratch slab per device."""
    elems_a = k_buf * m_dim * m_dim
    elems_b = elems_a
    elems_alt = k_buf * m_dim * n_dim
    need = elems_a + elems_b + elems_alt
    # Cache reusable 3-slot ping-pong slab on CUDA only (glibc already pools CPU), bounded to
    # <= 4 Mi elems (16 MiB FP32) so giant tensors never add persistent peak overhead (> 28.5 B/p).
    if (
        device.type != "cuda"
        or need > 4_194_304
        or torch.cuda.is_current_stream_capturing()
        or (getattr(torch, "compiler", None) is not None and torch.compiler.is_compiling())
    ):
        slab = torch.empty((need,), device=device, dtype=dtype)
    else:
        key = (device.type, -1 if device.index is None else int(device.index), dtype)
        slab = _NS5_SCRATCH_CACHE.get(key)
        # Re-use cached slab when large enough & not overly bloated (<= 4x needed)
        if slab is None or int(slab.numel()) < need or int(slab.numel()) > max(need * 4, 1_048_576):
            slab = torch.empty((need,), device=device, dtype=dtype)
            _NS5_SCRATCH_CACHE[key] = slab
    a_full = slab[:elems_a].view(k_buf, m_dim, m_dim)
    b_full = slab[elems_a : elems_a + elems_b].view(k_buf, m_dim, m_dim)
    x_alt_full = slab[elems_a + elems_b : need].view(k_buf, m_dim, n_dim)
    return a_full, b_full, x_alt_full


def zeropower_via_newtonschulz5(
    grad: torch.Tensor,
    *,
    steps: int = 5,
    eps: float = 1e-7,
    use_bf16: bool = False,
    use_polar_express: bool = False,
) -> torch.Tensor:
    """Ortogonalización matricial quintic Newton-Schulz en 5 iteraciones (Muon, 2D o 3D `bmm`).

    Elimina por completo losas transitorias `[K, M, N]` en `FP64` mediante pre-escalado invariante
    `L_inf` (`amax`) en `FP32`/`FP64` nativo, acumulación escalar Frobenius en `FP64`
    (`[k_c, 1, 1]`) y micro-lotes `chunk_k = 4` con `baddbmm` preasignado (`0` syncs host).
    """
    if bool(use_bf16):
        raise ValueError(
            "STRICT_FP32_POLICY_VIOLATION (#1934): use_bf16=True is forbidden in "
            "zeropower_via_newtonschulz5; pure IEEE float32/float64 is mandatory."
        )
    if grad.dtype not in (torch.float32, torch.float64):
        raise TypeError(
            f"STRICT_FP32_POLICY_VIOLATION (#1934): forbidden dtype {grad.dtype} "
            "in zeropower_via_newtonschulz5 (only float32/float64 allowed)."
        )
    if grad.ndim not in (2, 3):
        raise ValueError(
            f"zeropower_via_newtonschulz5 requiere tensor 2D o 3D; recibido ndim={grad.ndim}"
        )
    if isinstance(steps, bool) or not isinstance(steps, int) or steps < 1:
        raise ValueError("steps debe ser >= 1")
    if (
        isinstance(eps, bool)
        or not isinstance(eps, (int, float))
        or not math.isfinite(float(eps))
        or float(eps) < 0.0
    ):
        raise ValueError(f"eps debe ser un float finito >= 0.0; recibido {eps!r}")
    if grad.numel() == 0:
        return grad.clone()

    orig_dtype = grad.dtype
    calc_dtype = _stable_calc_dtype(orig_dtype)
    eps_rel = min(float(eps), 1e-12)
    coeff_seq = _resolve_newtonschulz5_coeffs(steps, use_polar_express=bool(use_polar_express))

    if grad.requires_grad and torch.is_grad_enabled():
        x_f = grad if grad.dtype == calc_dtype else grad.to(dtype=calc_dtype)
        transposed_ag = x_f.shape[-2] > x_f.shape[-1]
        if transposed_ag:
            x_f = x_f.transpose(-2, -1)
        dev_ag = x_f.device
        zero_ag = torch.zeros((), device=dev_ag, dtype=calc_dtype)
        one_ag = torch.ones((), device=dev_ag, dtype=calc_dtype)
        nan_ag = torch.full((), float("nan"), device=dev_ag, dtype=calc_dtype)
        fin_ag = torch.isfinite(x_f)
        nonfin_ag = (~fin_ag).any(dim=(-2, -1), keepdim=True)
        clean_ag = torch.where(fin_ag, x_f, zero_ag)
        amax_ag = clean_ag.detach().abs().amax(dim=(-2, -1), keepdim=True)
        has_nz_ag = (~nonfin_ag) & (amax_ag > 0.0)
        scaled_ag = torch.where(
            has_nz_ag, clean_ag / torch.where(has_nz_ag, amax_ag, one_ag), zero_ag
        )
        sq64_ag = (scaled_ag * scaled_ag).sum(dim=(-2, -1), keepdim=True, dtype=torch.float64)
        denom_ag = (torch.sqrt(sq64_ag.clamp_min(1e-300)) * 1.01 + eps_rel).to(dtype=calc_dtype)
        x_ag = torch.where(
            nonfin_ag,
            nan_ag,
            torch.where(has_nz_ag, scaled_ag / torch.where(has_nz_ag, denom_ag, one_ag), zero_ag),
        )
        for a, b, c in coeff_seq:
            a_mat = torch.matmul(x_ag, x_ag.transpose(-2, -1))
            b_mat = b * a_mat + c * torch.matmul(a_mat, a_mat)
            x_ag = a * x_ag + torch.matmul(b_mat, x_ag)
        if transposed_ag:
            x_ag = x_ag.transpose(-2, -1)
        return x_ag if x_ag.dtype == orig_dtype else x_ag.to(dtype=orig_dtype)

    with torch.inference_mode(False), torch.no_grad():
        x_in = grad if grad.dtype == calc_dtype else grad.to(dtype=calc_dtype)
        is_2d = x_in.ndim == 2
        x_3d = x_in.unsqueeze(0) if is_2d else x_in
        transposed = x_3d.shape[-2] > x_3d.shape[-1]
        if transposed:
            x_3d = x_3d.transpose(-2, -1)

        k_tot = int(x_3d.shape[0])
        m_dim = int(x_3d.shape[1])
        n_dim = int(x_3d.shape[2])
        chunk_k = 4
        k_buf = min(k_tot, chunk_k)
        dev = x_3d.device

        out_3d = torch.empty((k_tot, m_dim, n_dim), device=dev, dtype=calc_dtype)
        a_full, b_full, x_alt_full = _borrow_ns5_workspace(
            device=dev,
            dtype=calc_dtype,
            k_buf=k_buf,
            m_dim=m_dim,
            n_dim=n_dim,
        )

        zero_s = torch.zeros((), device=dev, dtype=calc_dtype)
        one_s = torch.ones((), device=dev, dtype=calc_dtype)
        nan_s = torch.full((), float("nan"), device=dev, dtype=calc_dtype)
        odd_steps = (steps % 2) == 1

        for start in range(0, k_tot, chunk_k):
            end = min(start + chunk_k, k_tot)
            k_c = end - start
            x_chunk = x_3d[start:end]
            out_slice = out_3d[start:end]
            alt_slice = x_alt_full[:k_c]
            a_buf = a_full[:k_c]
            b_buf = b_full[:k_c]

            x_cur, x_next = (alt_slice, out_slice) if odd_steps else (out_slice, alt_slice)

            torch.abs(x_chunk, out=x_next)
            amax = x_next.amax(dim=(-2, -1), keepdim=True)
            is_nonfinite = ~torch.isfinite(amax)
            has_nz = (~is_nonfinite) & (amax > 0.0)
            torch.where(has_nz, x_chunk, zero_s, out=x_cur)
            amax_safe = torch.where(has_nz, amax, one_s)
            x_cur.div_(amax_safe)

            torch.mul(x_cur, x_cur, out=x_next)
            sq_sum_64 = x_next.sum(dim=(-2, -1), keepdim=True, dtype=torch.float64)
            sq_sum_64.clamp_min_(1e-300).sqrt_().mul_(1.01).add_(eps_rel)
            denom = sq_sum_64.to(dtype=calc_dtype)
            denom_safe = torch.where(has_nz, denom, one_s)
            x_cur.div_(denom_safe)
            torch.where(is_nonfinite, nan_s, x_cur, out=x_cur)

            for a, b, c in coeff_seq:
                torch.bmm(x_cur, x_cur.transpose(-2, -1), out=a_buf)
                torch.baddbmm(a_buf, a_buf, a_buf, beta=b, alpha=c, out=b_buf)
                torch.baddbmm(x_cur, b_buf, x_cur, beta=a, alpha=1.0, out=x_next)
                x_cur, x_next = x_next, x_cur

        res = out_3d.transpose(-2, -1) if transposed else out_3d
        if is_2d:
            res = res.squeeze(0)
        return res if res.dtype == orig_dtype else res.to(dtype=orig_dtype)


def _is_router_param(name: str) -> bool:
    low = name.lower()
    return any(tok in low for tok in _ROUTER_PARAM_TOKENS)


def _is_head_or_embedding_param(name: str) -> bool:
    low = name.lower()
    if low.startswith("head.") or ".head." in low:
        return True
    return any(tok in low for tok in _HEAD_OR_EMBED_TOKENS)


def _partition_model_parameters(
    model: nn.Module,
    *,
    lr: float,
    weight_decay: float,
    router_lr_scale: float,
    enable_muon: bool,
    muon_lr_scale: float = 1.0,
) -> list[dict[str, Any]]:
    """Particiona parámetros en grupos Muon 2D/3D-MoE ocultos, AdamW y routers (`3x`)."""
    muon_hidden: list[nn.Parameter] = []
    adamw_decay: list[nn.Parameter] = []
    adamw_no_decay: list[nn.Parameter] = []
    router_decay: list[nn.Parameter] = []
    router_no_decay: list[nn.Parameter] = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        is_router = _is_router_param(name)
        no_decay = param.ndim <= 1 or name.endswith(".bias") or "norm" in name.lower()
        if is_router:
            (router_no_decay if no_decay else router_decay).append(param)
            continue

        eligible_muon = (
            enable_muon
            and (
                (param.ndim == 2 and min(param.shape[0], param.shape[1]) >= 2)
                or (
                    param.ndim == 3
                    and param.shape[0] >= 1
                    and min(param.shape[1], param.shape[2]) >= 2
                )
            )
            and not no_decay
            and not _is_head_or_embedding_param(name)
        )
        if eligible_muon:
            muon_hidden.append(param)
        elif no_decay:
            adamw_no_decay.append(param)
        else:
            adamw_decay.append(param)

    groups: list[dict[str, Any]] = []
    if muon_hidden:
        groups.append(
            dict(
                params=muon_hidden,
                lr=lr * muon_lr_scale,
                weight_decay=weight_decay,
                use_muon=True,
                group_role="muon_hidden",
            )
        )
    if adamw_decay:
        groups.append(
            dict(
                params=adamw_decay,
                lr=lr,
                weight_decay=weight_decay,
                use_muon=False,
                group_role="adamw_decay",
            )
        )
    if adamw_no_decay:
        groups.append(
            dict(
                params=adamw_no_decay,
                lr=lr,
                weight_decay=0.0,
                use_muon=False,
                group_role="adamw_no_decay",
            )
        )
    if router_decay:
        groups.append(
            dict(
                params=router_decay,
                lr=lr * router_lr_scale,
                weight_decay=weight_decay,
                use_muon=False,
                group_role="router_decay",
            )
        )
    if router_no_decay:
        groups.append(
            dict(
                params=router_no_decay,
                lr=lr * router_lr_scale,
                weight_decay=0.0,
                use_muon=False,
                group_role="router_no_decay",
            )
        )
    return groups


def _normalize_muon_step_tensor(s_prev: Any, device: torch.device) -> torch.Tensor:
    """Zero-sync normalization of optimizer `state['step']` onto `device` as 0-D `int64`.

    Preserves checkpointed tensor step counters across cross-device `load_state_dict()` resume
    (where PyTorch leaves non-capturable `state['step']` on CPU) and legacy `int32`/`float32`
    tensor checkpoints without triggering any host-device sync, while failing closed (`ValueError`)
    on negative (`< 0`), `NaN`, `±Inf`, overflow (`> 2**62`), or fractional (`2.5`) steps.
    """
    max_step_i64 = 1 << 62
    if isinstance(s_prev, torch.Tensor):
        u16 = getattr(torch, "uint16", None)
        u32 = getattr(torch, "uint32", None)
        u64 = getattr(torch, "uint64", None)
        if (
            s_prev.numel() != 1
            or s_prev.dtype == torch.bool
            or s_prev.is_complex()
            or s_prev.dtype in (u16, u32, u64)
        ):
            raise ValueError(
                f"Invalid optimizer state['step'] tensor shape={tuple(s_prev.shape)} "
                f"dtype={s_prev.dtype}"
            )
        if s_prev.device.type == "cpu":
            raw = ctypes.string_at(s_prev.data_ptr(), s_prev.element_size())
            dt = s_prev.dtype
            if dt == torch.int64:
                vi = int(struct.unpack("=q", raw)[0])
            elif dt == torch.int32:
                vi = int(struct.unpack("=i", raw)[0])
            elif dt == torch.int16:
                vi = int(struct.unpack("=h", raw)[0])
            elif dt == torch.int8:
                vi = int(struct.unpack("=b", raw)[0])
            elif dt == torch.uint8:
                vi = int(struct.unpack("=B", raw)[0])
            elif dt in (torch.float64, torch.float32, torch.float16, torch.bfloat16):
                if dt == torch.float64:
                    vf = float(struct.unpack("=d", raw)[0])
                elif dt == torch.float32:
                    vf = float(struct.unpack("=f", raw)[0])
                elif dt == torch.float16:
                    vf = float(struct.unpack("=e", raw)[0])
                else:
                    u16_bits = int(struct.unpack("=H", raw)[0])
                    vf = float(struct.unpack("=f", struct.pack("=I", u16_bits << 16))[0])
                if (
                    not math.isfinite(vf)
                    or vf < 0.0
                    or vf > float(max_step_i64)
                    or not vf.is_integer()
                ):
                    raise ValueError(f"Invalid optimizer state['step'] tensor value={vf!r}")
                vi = int(vf)
            else:
                raise ValueError(f"Unsupported optimizer state['step'] tensor dtype={dt}")
            if vi < 0 or vi > max_step_i64:
                raise ValueError(f"Invalid optimizer state['step'] tensor value={vi}")
            if s_prev.device == device and dt == torch.int64 and s_prev.ndim == 0:
                return s_prev
            return torch.full((), vi, device=device, dtype=torch.int64)
        if s_prev.is_floating_point():
            sf = s_prev.detach().to(device=device, dtype=torch.float64).reshape(())
            ok_sf = (
                torch.isfinite(sf)
                & (sf >= 0.0)
                & (sf <= float(max_step_i64))
                & (sf == torch.trunc(sf))
            )
            return torch.where(ok_sf, sf, torch.zeros_like(sf)).to(dtype=torch.int64)
        if s_prev.dtype not in (
            torch.int64,
            torch.int32,
            torch.int16,
            torch.int8,
            torch.uint8,
        ):
            raise ValueError(f"Unsupported optimizer state['step'] tensor dtype={s_prev.dtype}")
        if s_prev.device == device and s_prev.dtype == torch.int64 and s_prev.ndim == 0:
            s_prev.clamp_(0, max_step_i64)
            return s_prev
        return (
            s_prev.detach().to(device=device, dtype=torch.int64).reshape(()).clamp(0, max_step_i64)
        )
    if isinstance(s_prev, bool) or not isinstance(s_prev, (int, float)):
        raise TypeError(f"Invalid optimizer state['step']={s_prev!r}")
    if isinstance(s_prev, float):
        if (
            not math.isfinite(s_prev)
            or s_prev < 0.0
            or s_prev > float(max_step_i64)
            or not s_prev.is_integer()
        ):
            raise ValueError(f"Invalid optimizer state['step']={s_prev!r}")
        s_int = int(s_prev)
    else:
        if s_prev < 0 or s_prev > max_step_i64:
            raise ValueError(f"Invalid optimizer state['step']={s_prev!r}")
        s_int = int(s_prev)
    return torch.full((), s_int, device=device, dtype=torch.int64)


def _assert_muon_strict_fp32_runtime(module: nn.Module | None = None) -> None:
    """Enforce `#1934` IEEE FP32/FP64 across ALL 9 precision nodes on CPU and CUDA."""
    from mars_titan.ops.blackwell_async_concurrency import (
        assert_strict_ieee_fp32_runtime_policy,
    )
    from mars_titan.v15.tier_b.intra_family_deep_coupling import assert_v15_strict_fp32_runtime

    assert_strict_ieee_fp32_runtime_policy()
    assert_v15_strict_fp32_runtime(module=module)


class MuonHybridOptimizer(torch.optim.Optimizer):
    """Optimizador híbrido Muon (NS-5 batcheado por `bmm` en 2D/3D-MoE) + AdamW `_foreach_*`.

    Vectoriza actualizaciones con `torch._foreach_*` y `torch.bmm` por forma matricial para
    eliminar la tormenta de lanzamientos CUDA, manteniendo seguimiento de `step` por parámetro
    y cero sincronizaciones host en `step()`.
    """

    def __init__(
        self,
        params: nn.Module | Iterable[torch.Tensor] | Iterable[dict[str, Any]],
        *,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
        betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-10,
        router_lr_scale: float = 1.0 / 3.0,
        muon_lr_scale: float = 1.0,
        rms_match_adamw: bool = True,
        modular_duality: bool = False,
        use_bf16_ns: bool = False,
        strict_v15_fp32: bool = True,
    ) -> None:
        if (
            isinstance(lr, bool)
            or not isinstance(lr, (int, float))
            or not math.isfinite(float(lr))
            or float(lr) <= 0.0
        ):
            raise ValueError("lr debe ser finito y > 0")
        if (
            isinstance(momentum, bool)
            or not isinstance(momentum, (int, float))
            or not math.isfinite(float(momentum))
            or not (0.0 <= float(momentum) < 1.0)
        ):
            raise ValueError("momentum debe pertenecer a [0, 1)")
        if isinstance(ns_steps, bool) or int(ns_steps) < 1:
            raise ValueError("ns_steps debe ser >= 1")
        self.strict_v15_fp32: bool = bool(strict_v15_fp32)
        if self.strict_v15_fp32:
            if use_bf16_ns:
                raise ValueError(
                    "V15_STRICT_FP32_VIOLATION / STRICT_FP32_POLICY_VIOLATION (#1934): "
                    "MuonHybridOptimizer(use_bf16_ns=True) is forbidden under pure IEEE FP32/FP64"
                )
            _assert_muon_strict_fp32_runtime(params if isinstance(params, nn.Module) else None)

        pre_mod_dual_flags: list[bool] = []
        if isinstance(params, nn.Module):
            param_groups: Any = _partition_model_parameters(
                params,
                lr=lr,
                weight_decay=weight_decay,
                router_lr_scale=router_lr_scale,
                enable_muon=True,
                muon_lr_scale=muon_lr_scale,
            )
            pre_mod_dual_flags = [False] * len(param_groups)
        else:
            param_groups = list(params)
            if param_groups and isinstance(param_groups[0], dict):
                pre_mod_dual_flags = [
                    bool(raw_g.get("modular_duality", False)) if isinstance(raw_g, dict) else False
                    for raw_g in param_groups
                ]

        defaults = dict(
            lr=float(lr),
            weight_decay=float(weight_decay),
            momentum=float(momentum),
            nesterov=bool(nesterov),
            ns_steps=int(ns_steps),
            betas=(float(betas[0]), float(betas[1])),
            eps=float(eps),
            use_muon=False,
            group_role="adamw_default",
            rms_match_adamw=bool(rms_match_adamw) and not bool(modular_duality),
            modular_duality=bool(modular_duality),
            use_bf16_ns=bool(use_bf16_ns),
            step=0,
        )
        super().__init__(param_groups, defaults)
        if bool(modular_duality):
            for idx, grp in enumerate(self.param_groups):
                if bool(grp.get("use_muon", False)):
                    pre_md = idx < len(pre_mod_dual_flags) and pre_mod_dual_flags[idx]
                    grp["modular_duality"] = True
                    if not pre_md and not bool(grp.get("_mup_width_undone", False)):
                        w_sc = grp.get("mup_width_lr_scale", grp.get("mup_lr_scale"))
                        if isinstance(w_sc, (int, float)) and float(w_sc) > 0.0:
                            grp["lr"] = float(grp["lr"]) / float(w_sc)
                            grp["_mup_width_undone"] = True
        _c32 = getattr(torch, "complex32", None)
        for group in self.param_groups:
            if self.strict_v15_fp32:
                if bool(group.get("use_bf16_ns", False)):
                    raise ValueError(
                        "V15_STRICT_FP32_VIOLATION / STRICT_FP32_POLICY_VIOLATION (#1934): "
                        "MuonHybridOptimizer param_group use_bf16_ns=True is forbidden"
                    )
                for p in group["params"]:
                    if (
                        (p.is_floating_point() and p.dtype not in (torch.float32, torch.float64))
                        or p.is_complex()
                        or (_c32 is not None and p.dtype == _c32)
                    ):
                        raise TypeError(
                            "V15_STRICT_FP32_VIOLATION / STRICT_FP32_POLICY_VIOLATION (#1934): "
                            f"MuonHybridOptimizer received non-FP32/FP64 param dtype={p.dtype}"
                        )
            if group.get("use_muon", False):
                for p in group["params"]:
                    if p.ndim not in (2, 3):
                        raise ValueError(
                            f"Los grupos Muon aceptan tensores 2D o 3D; recibido ndim={p.ndim}"
                        )

    @classmethod
    def from_model(
        cls,
        model: nn.Module,
        *,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        router_lr_scale: float = 1.0 / 3.0,
        **kwargs: Any,
    ) -> MuonHybridOptimizer:
        return cls(
            model,
            lr=lr,
            weight_decay=weight_decay,
            router_lr_scale=router_lr_scale,
            **kwargs,
        )

    @torch.no_grad()
    def step(self, closure: Callable[[], torch.Tensor] | None = None) -> torch.Tensor | None:
        if bool(getattr(self, "strict_v15_fp32", True)):
            _assert_muon_strict_fp32_runtime()
            _c32 = getattr(torch, "complex32", None)
            for group in self.param_groups:
                if bool(group.get("use_bf16_ns", False)):
                    raise ValueError(
                        "V15_STRICT_FP32_VIOLATION / STRICT_FP32_POLICY_VIOLATION (#1934): "
                        "MuonHybridOptimizer param_group use_bf16_ns=True is forbidden"
                    )
                glr = group.get("lr")
                if (
                    isinstance(glr, bool)
                    or not isinstance(glr, (int, float))
                    or not math.isfinite(float(glr))
                    or float(glr) <= 0.0
                ):
                    raise ValueError(f"lr debe ser finito y > 0; recibido {glr!r}")
                for p in group["params"]:
                    if (
                        (p.is_floating_point() and p.dtype not in (torch.float32, torch.float64))
                        or p.is_complex()
                        or (_c32 is not None and p.dtype == _c32)
                    ):
                        raise TypeError(
                            "V15_STRICT_FP32_VIOLATION / STRICT_FP32_POLICY_VIOLATION (#1934): "
                            f"MuonHybridOptimizer.step received non-FP32/FP64 param dtype={p.dtype}"
                        )
                    if p.grad is not None and (
                        (
                            p.grad.is_floating_point()
                            and p.grad.dtype not in (torch.float32, torch.float64)
                        )
                        or p.grad.is_complex()
                        or (_c32 is not None and p.grad.dtype == _c32)
                    ):
                        raise TypeError(
                            "V15_STRICT_FP32_VIOLATION / STRICT_FP32_POLICY_VIOLATION (#1934): "
                            "MuonHybridOptimizer.step received "
                            f"non-FP32/FP64 grad dtype={p.grad.dtype}"
                        )
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = float(group["lr"])
            wd = float(group["weight_decay"])
            use_muon = bool(group.get("use_muon", False))

            if use_muon:
                mom = float(group["momentum"])
                nesterov = bool(group["nesterov"])
                ns_steps = int(group["ns_steps"])
                rms_match = bool(group["rms_match_adamw"])
                mod_dual = bool(group.get("modular_duality", False))
                use_bf16_ns = bool(group["use_bf16_ns"])

                # Agrupar por (device, calc_dtype) para operaciones `_foreach_*` y `bmm`
                muon_buckets: dict[
                    tuple[torch.device, torch.dtype],
                    tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]],
                ] = {}
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    calc_dt = _stable_calc_dtype(p.dtype)
                    g = p.grad.detach()
                    if g.dtype != calc_dt:
                        g = g.to(dtype=calc_dt)
                    st = self.state[p]
                    if "momentum_buffer" not in st:
                        st["momentum_buffer"] = torch.zeros_like(g)
                    st["step"] = _normalize_muon_step_tensor(st.get("step", 0), p.device)
                    if p.numel() == 0:
                        continue
                    key = (p.device, calc_dt)
                    if key not in muon_buckets:
                        muon_buckets[key] = ([], [], [])
                    ps_b, gs_b, bufs_b = muon_buckets[key]
                    ps_b.append(p)
                    gs_b.append(g)
                    bufs_b.append(st["momentum_buffer"])

                if not muon_buckets:
                    continue

                for (dev_b, calc_dt), (ps_b, gs_b, bufs_b) in muon_buckets.items():
                    # #2745 P1-2 & Wave-3 CX-08: Zero-sync per-tensor finiteness guard + per-slice
                    # zero-grad activity gate (`g_nz`) so transient NaN/Inf never poisons state and
                    # zero-grad matrices / unrouted 3D MoE experts incur 0.000e+00 Frobenius drift.
                    zero_b = torch.zeros((), device=dev_b, dtype=calc_dt)
                    g_fins = [torch.isfinite(g).all() for g in gs_b]
                    gs_safe = [
                        torch.where(gf, g, zero_b) for gf, g in zip(g_fins, gs_b, strict=True)
                    ]
                    g_nzs = [
                        gf & (g_s != 0.0).any(dim=(-2, -1), keepdim=True)
                        for gf, g_s in zip(g_fins, gs_safe, strict=True)
                    ]
                    m_cands = list(torch._foreach_mul(bufs_b, mom))
                    torch._foreach_add_(m_cands, gs_safe)
                    for b_t, mc_t, g_nz in zip(bufs_b, m_cands, g_nzs, strict=True):
                        b_t.copy_(torch.where(g_nz & torch.isfinite(mc_t), mc_t, b_t))
                    g_effs = (
                        [
                            torch.where(g_nz, g_s + mom * b_t, zero_b)
                            for g_nz, g_s, b_t in zip(g_nzs, gs_safe, bufs_b, strict=True)
                        ]
                        if nesterov
                        else [
                            torch.where(g_nz, b_t, zero_b)
                            for g_nz, b_t in zip(g_nzs, bufs_b, strict=True)
                        ]
                    )

                    # Agrupar por (ndim, rows, cols) para orientación exacta 2D vs 3D MoE
                    shape_groups: dict[tuple[int, int, int], list[int]] = {}
                    for i, g_eff in enumerate(g_effs):
                        rc = (int(g_eff.ndim), int(g_eff.shape[-2]), int(g_eff.shape[-1]))
                        shape_groups.setdefault(rc, []).append(i)

                    orths: list[torch.Tensor | None] = [None] * len(ps_b)
                    alphas: list[float] = [0.0] * len(ps_b)
                    for (ndim_g, rows, cols), idxs in shape_groups.items():
                        if mod_dual:
                            d_out, d_in = (rows, cols) if ndim_g == 2 else (cols, rows)
                            scale = math.sqrt(float(d_out) / float(d_in))
                        elif rms_match:
                            scale = 0.2 * math.sqrt(float(max(rows, cols)))
                        else:
                            scale = math.sqrt(max(1.0, float(rows) / float(cols)))
                        alpha_val = -lr * scale
                        if len(idxs) == 1 and g_effs[idxs[0]].ndim == 2:
                            i0 = idxs[0]
                            orths[i0] = zeropower_via_newtonschulz5(
                                g_effs[i0], steps=ns_steps, use_bf16=use_bf16_ns
                            )
                            alphas[i0] = alpha_val
                        else:
                            slices: list[torch.Tensor] = []
                            counts: list[int] = []
                            for idx in idxs:
                                t = g_effs[idx]
                                if t.ndim == 2:
                                    slices.append(t.unsqueeze(0))
                                    counts.append(1)
                                else:
                                    slices.append(t)
                                    counts.append(int(t.shape[0]))
                            batched_in = slices[0] if len(slices) == 1 else torch.cat(slices, dim=0)
                            batched_out = zeropower_via_newtonschulz5(
                                batched_in, steps=ns_steps, use_bf16=use_bf16_ns
                            )
                            split_outs = (
                                [batched_out]
                                if len(counts) == 1
                                else list(torch.split(batched_out, counts, dim=0))
                            )
                            for idx, out_chunk in zip(idxs, split_outs, strict=True):
                                orths[idx] = (
                                    out_chunk.squeeze(0) if g_effs[idx].ndim == 2 else out_chunk
                                )
                                alphas[idx] = alpha_val

                    same_ps: list[torch.Tensor] = []
                    same_orths: list[torch.Tensor] = []
                    same_alphas: list[float] = []
                    cast_ps: list[torch.Tensor] = []
                    cast_orths: list[torch.Tensor] = []
                    cast_alphas: list[float] = []
                    for p, orth_t, a_v, g_nz in zip(ps_b, orths, alphas, g_nzs, strict=True):
                        if not (orth_t is not None):
                            raise RuntimeError("Invariant violation: orth_t is not None")
                        orth_eff = torch.where(g_nz, orth_t, zero_b)
                        if p.dtype == calc_dt:
                            same_ps.append(p)
                            same_orths.append(orth_eff)
                            same_alphas.append(a_v)
                        else:
                            cast_ps.append(p)
                            cast_orths.append(orth_eff)
                            cast_alphas.append(a_v)

                    if same_ps:
                        same_fins = [
                            (gf, g_nz)
                            for p_i, gf, g_nz in zip(ps_b, g_fins, g_nzs, strict=True)
                            if p_i.dtype == calc_dt
                        ]
                        for p, orth_t, a_v, (gf, g_nz) in zip(
                            same_ps, same_orths, same_alphas, same_fins, strict=True
                        ):
                            p_upd = (p * (1.0 - lr * wd) if wd != 0.0 else p) + orth_t * a_v
                            p_cand = torch.where(g_nz, p_upd, p)
                            ok_m = gf & torch.isfinite(p_cand).all()
                            p.copy_(torch.where(ok_m, p_cand, p))
                            self.state[p]["step"].add_((ok_m & g_nz.any()).to(dtype=torch.int64))
                    if cast_ps:
                        cast_fins = [
                            (gf, g_nz)
                            for p_i, gf, g_nz in zip(ps_b, g_fins, g_nzs, strict=True)
                            if p_i.dtype != calc_dt
                        ]
                        p_fs = [p.detach().to(dtype=calc_dt) for p in cast_ps]
                        for p, p_f, orth_t, a_v, (gf, g_nz) in zip(
                            cast_ps, p_fs, cast_orths, cast_alphas, cast_fins, strict=True
                        ):
                            p_upd = (p_f * (1.0 - lr * wd) if wd != 0.0 else p_f) + orth_t * a_v
                            p_cand = torch.where(g_nz, p_upd, p_f)
                            ok_m = gf & torch.isfinite(p_cand).all()
                            p_safe = torch.where(ok_m, p_cand, p_f)
                            p.copy_(p_safe.to(dtype=p.dtype))
                            self.state[p]["step"].add_((ok_m & g_nz.any()).to(dtype=torch.int64))
            else:
                beta1, beta2 = group["betas"]
                eps = float(group["eps"])
                adam_buckets: dict[
                    tuple[torch.device, torch.dtype, bool],
                    tuple[
                        list[torch.Tensor],
                        list[torch.Tensor],
                        list[torch.Tensor],
                        list[torch.Tensor],
                        list[torch.Tensor],
                    ],
                ] = {}
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    calc_dt = _stable_calc_dtype(p.dtype)
                    g = p.grad.detach()
                    if g.dtype != calc_dt:
                        g = g.to(dtype=calc_dt)
                    st = self.state[p]
                    if "exp_avg" not in st:
                        st["exp_avg"] = torch.zeros_like(g)
                        st["exp_avg_sq"] = torch.zeros_like(g)
                    st["step"] = _normalize_muon_step_tensor(st.get("step", 0), p.device)
                    if p.numel() == 0:
                        continue
                    bkey = (p.device, calc_dt, p.dtype == calc_dt)
                    if bkey not in adam_buckets:
                        adam_buckets[bkey] = ([], [], [], [], [])
                    ps_b, gs_b, avgs_b, sqs_b, steps_b = adam_buckets[bkey]
                    ps_b.append(p)
                    gs_b.append(g)
                    avgs_b.append(st["exp_avg"])
                    sqs_b.append(st["exp_avg_sq"])
                    steps_b.append(st["step"])

                if not adam_buckets:
                    continue
                group["step"] = int(group.get("step", 0)) + 1

                for (_, calc_dt, same_dt), (
                    ps_b,
                    gs_b,
                    avgs_b,
                    sqs_b,
                    steps_b,
                ) in adam_buckets.items():
                    # Pass-5 [P2-2]: 0-D int64 on-device `st["step"]` increments ONLY when the
                    # gradient and candidate moments are finite (`0` host syncs, `0` state_dict
                    # dtype drift, `0%` bias-correction shrinkage after skipped NaN/Inf steps).
                    fs_cands = [(st_t + 1).to(dtype=torch.float64) for st_t in steps_b]
                    step_sizes = [lr / (1.0 - torch.pow(beta1, fc)) for fc in fs_cands]
                    bc2_sqrts = [torch.sqrt(1.0 - torch.pow(beta2, fc)) for fc in fs_cands]
                    g_fins = [torch.isfinite(g).all() for g in gs_b]
                    gs_clean = [
                        torch.where(gf, g, torch.zeros_like(g))
                        for g, gf in zip(gs_b, g_fins, strict=True)
                    ]
                    # Neon P2-2: Per-parameter zero-grad activity gate (`has_nonzero_grad`) so
                    # raw-list / `use_muon=False` AdamW params with `grad == 0` incur 0.000e+00
                    # idle weight-decay drift even when `weight_decay > 0` (`0` host syncs).
                    g_nzs = [
                        gf & (gc != 0.0).any() for gf, gc in zip(g_fins, gs_clean, strict=True)
                    ]
                    m_cands = [
                        avg * beta1 + gc * (1.0 - beta1)
                        for avg, gc in zip(avgs_b, gs_clean, strict=True)
                    ]
                    v_cands = [
                        sq * beta2 + gc * gc * (1.0 - beta2)
                        for sq, gc in zip(sqs_b, gs_clean, strict=True)
                    ]
                    denoms = [
                        torch.sqrt(vc) / b.to(dtype=calc_dt) + eps
                        for vc, b in zip(v_cands, bc2_sqrts, strict=True)
                    ]
                    for p, avg, sq, mc, vc, den, g_nz, ss, st_t in zip(
                        ps_b,
                        avgs_b,
                        sqs_b,
                        m_cands,
                        v_cands,
                        denoms,
                        g_nzs,
                        step_sizes,
                        steps_b,
                        strict=True,
                    ):
                        p_f = p if same_dt else p.detach().to(dtype=calc_dt)
                        p_base = p_f * (1.0 - lr * wd) if wd != 0.0 else p_f
                        p_cand = p_base - ss.to(dtype=calc_dt) * (mc / den)
                        ok_t = (
                            g_nz
                            & torch.isfinite(mc).all()
                            & torch.isfinite(vc).all()
                            & torch.isfinite(p_cand).all()
                        )
                        avg.copy_(torch.where(ok_t, mc, avg))
                        sq.copy_(torch.where(ok_t, vc, sq))
                        st_t.add_(ok_t.to(dtype=torch.int64))
                        if same_dt:
                            p.copy_(torch.where(ok_t, p_cand, p))
                        else:
                            p.copy_(torch.where(ok_t, p_cand, p_f).to(dtype=p.dtype))

        return loss


class ScheduleFreeAdamW(torch.optim.Optimizer):
    """Schedule-Free AdamW vectorizado (`_foreach_*`, Defazio et al., NeurIPS 2024).

    Mantiene iterados `(x, z)` en `float32` y conmuta `p.data` entre el punto interpolado de
    entrenamiento `y = (1 - beta1) * z + beta1 * x` (`train()`) y el promedio `x` (`eval()`).
    Lanza `RuntimeError` si `step()` se invoca en modo `eval()` salvo `allow_auto_train=True`.
    Cero dependencias externas y cero sincronizaciones host en `step()`.
    """

    def __init__(
        self,
        params: nn.Module | Iterable[torch.Tensor] | Iterable[dict[str, Any]],
        *,
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-10,
        weight_decay: float = 1e-4,
        warmup_steps: int = 0,
        weight_lr_power: float = 2.0,
        router_lr_scale: float = 1.0 / 3.0,
        allow_auto_train: bool = False,
    ) -> None:
        if lr <= 0.0:
            raise ValueError("lr debe ser > 0")
        if warmup_steps < 0:
            raise ValueError("warmup_steps debe ser >= 0")

        if isinstance(params, nn.Module):
            param_groups: Any = _partition_model_parameters(
                params,
                lr=lr,
                weight_decay=weight_decay,
                router_lr_scale=router_lr_scale,
                enable_muon=False,
            )
        else:
            param_groups = params

        defaults = dict(
            lr=float(lr),
            betas=(float(betas[0]), float(betas[1])),
            eps=float(eps),
            weight_decay=float(weight_decay),
            warmup_steps=int(warmup_steps),
            weight_lr_power=float(weight_lr_power),
            step=0,
            weight_sum=0.0,
            train_mode=True,
        )
        super().__init__(param_groups, defaults)
        self.allow_auto_train = bool(allow_auto_train)

    @torch.no_grad()
    def eval(self) -> None:
        """Coloca los parámetros del modelo en el iterado promediado `x_t` para evaluación."""
        for group in self.param_groups:
            if not group.get("train_mode", True):
                continue
            same_ps: list[torch.Tensor] = []
            same_xs: list[torch.Tensor] = []
            for p in group["params"]:
                st = self.state.get(p)
                if st is not None and "x" in st:
                    x_t = st["x"]
                    if x_t.dtype == p.dtype:
                        same_ps.append(p)
                        same_xs.append(x_t)
                    else:
                        p.copy_(x_t.to(dtype=p.dtype))
            if same_ps:
                torch._foreach_copy_(same_ps, same_xs)
            group["train_mode"] = False

    @torch.no_grad()
    def train(self) -> None:
        """Restaura el punto interpolado `y_t = (1 - beta1) * z_t + beta1 * x_t` para entrenar."""
        for group in self.param_groups:
            if group.get("train_mode", True):
                continue
            beta1 = float(group["betas"][0])
            buckets: dict[
                tuple[torch.device, torch.dtype, bool],
                tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]],
            ] = {}
            for p in group["params"]:
                st = self.state.get(p)
                if st is not None and "x" in st and "z" in st:
                    x_t, z_t = st["x"], st["z"]
                    bkey = (p.device, x_t.dtype, p.dtype == x_t.dtype)
                    if bkey not in buckets:
                        buckets[bkey] = ([], [], [])
                    ps_b, xs_b, zs_b = buckets[bkey]
                    ps_b.append(p)
                    xs_b.append(x_t)
                    zs_b.append(z_t)
            for (_, _, same_dt), (ps_b, xs_b, zs_b) in buckets.items():
                ys_b = torch._foreach_lerp(zs_b, xs_b, beta1)
                if same_dt:
                    torch._foreach_copy_(ps_b, ys_b)
                else:
                    for p, y_t in zip(ps_b, ys_b, strict=True):
                        p.copy_(y_t.to(dtype=p.dtype))
            group["train_mode"] = True

    @torch.no_grad()
    def step(self, closure: Callable[[], torch.Tensor] | None = None) -> torch.Tensor | None:
        if any(not group.get("train_mode", True) for group in self.param_groups):
            if self.allow_auto_train:
                self.train()
            else:
                raise RuntimeError(
                    "ScheduleFreeAdamW.step() invocado en modo eval(): los gradientes deben "
                    "calcularse en y_t tras llamar explícitamente a optimizer.train()."
                )

        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = float(group["lr"])
            beta1, beta2 = group["betas"]
            eps = float(group["eps"])
            wd = float(group["weight_decay"])
            warmup_steps = int(group["warmup_steps"])
            r_pow = float(group["weight_lr_power"])

            sf_buckets: dict[
                tuple[torch.device, torch.dtype, bool],
                tuple[
                    list[torch.Tensor],
                    list[torch.Tensor],
                    list[torch.Tensor],
                    list[torch.Tensor],
                    list[torch.Tensor],
                    list[torch.Tensor],
                    list[torch.Tensor],
                    list[torch.Tensor],
                ],
            ] = {}

            for p in group["params"]:
                if p.grad is None:
                    continue
                calc_dt = _stable_calc_dtype(p.dtype)
                grad = p.grad.detach()
                if grad.dtype != calc_dt:
                    grad = grad.to(dtype=calc_dt)
                y = p.detach() if p.dtype == calc_dt else p.detach().to(dtype=calc_dt)
                st = self.state[p]
                if "z" not in st:
                    st["z"] = y.clone()
                    st["x"] = y.clone()
                    st["exp_avg_sq"] = torch.zeros_like(y)
                    st["step"] = torch.zeros((), device=p.device, dtype=torch.int64)
                    st["weight_sum"] = torch.zeros((), device=p.device, dtype=calc_dt)
                else:
                    st["step"] = _normalize_muon_step_tensor(st.get("step", 0), p.device)
                    ws_prev = st.get("weight_sum", 0.0)
                    st["weight_sum"] = (
                        ws_prev.to(device=p.device, dtype=calc_dt)
                        if isinstance(ws_prev, torch.Tensor)
                        else torch.tensor(float(ws_prev), device=p.device, dtype=calc_dt)
                    )
                if p.numel() == 0:
                    continue
                bkey = (p.device, calc_dt, p.dtype == calc_dt)
                if bkey not in sf_buckets:
                    sf_buckets[bkey] = ([], [], [], [], [], [], [], [])
                ps_b, gs_b, ys_b, xs_b, zs_b, vs_b, steps_b, wsums_b = sf_buckets[bkey]
                ps_b.append(p)
                gs_b.append(grad)
                ys_b.append(y)
                xs_b.append(st["x"])
                zs_b.append(st["z"])
                vs_b.append(st["exp_avg_sq"])
                steps_b.append(st["step"])
                wsums_b.append(st["weight_sum"])

            if not sf_buckets:
                continue
            first_dev = next(iter(sf_buckets.keys()))[0]
            group_all_finite = torch.ones((), device=first_dev, dtype=torch.bool)

            for (_, calc_dt, same_dt), (
                ps_b,
                gs_b,
                ys_b,
                xs_b,
                zs_b,
                vs_b,
                steps_b,
                wsums_b,
            ) in sf_buckets.items():
                # Wave-3 CX-08: Zero-sync per-tensor finiteness guard so transient NaN/Inf
                # gradients NEVER poison (v, z, x, p, step, weight_sum) and incur 0 host syncs.
                g_fins = [torch.isfinite(g).all() for g in gs_b]
                gs_clean = [
                    torch.where(gf, g, torch.zeros_like(g))
                    for g, gf in zip(gs_b, g_fins, strict=True)
                ]
                for p, gc, y_t, x_t, z_t, v_t, st_t, ws_t, gf in zip(
                    ps_b,
                    gs_clean,
                    ys_b,
                    xs_b,
                    zs_b,
                    vs_b,
                    steps_b,
                    wsums_b,
                    g_fins,
                    strict=True,
                ):
                    fc = (st_t + 1).to(dtype=torch.float64)
                    sched_t = (
                        torch.clamp(fc / float(warmup_steps), max=1.0)
                        if warmup_steps > 0
                        else torch.ones_like(fc)
                    )
                    lr_t = lr * sched_t
                    weight_t = torch.pow(lr_t, r_pow) if lr > 0.0 else torch.zeros_like(lr_t)
                    ws_cand = ws_t.to(dtype=torch.float64) + weight_t
                    ckp1_t = torch.where(
                        ws_cand > 0.0,
                        weight_t / ws_cand.clamp_min(1e-300),
                        torch.zeros_like(ws_cand),
                    )
                    bc2_sqrt_t = torch.sqrt(1.0 - torch.pow(beta2, fc))
                    v_cand = v_t * beta2 + gc * gc * (1.0 - beta2)
                    denom = torch.sqrt(v_cand) / bc2_sqrt_t.to(dtype=calc_dt) + eps
                    upd = gc / denom
                    if wd != 0.0:
                        upd = upd + y_t * wd
                    z_cand = z_t - lr_t.to(dtype=calc_dt) * upd
                    x_cand = torch.lerp(x_t, z_cand, ckp1_t.to(dtype=calc_dt))
                    y_next = torch.lerp(z_cand, x_cand, beta1)
                    ws_cand_dt = ws_cand.to(dtype=calc_dt)
                    ok_t = (
                        gf
                        & torch.isfinite(v_cand).all()
                        & torch.isfinite(z_cand).all()
                        & torch.isfinite(x_cand).all()
                        & torch.isfinite(y_next).all()
                        & torch.isfinite(ws_cand_dt).all()
                    )
                    group_all_finite = group_all_finite & ok_t.to(device=first_dev)
                    v_t.copy_(torch.where(ok_t, v_cand, v_t))
                    z_t.copy_(torch.where(ok_t, z_cand, z_t))
                    x_t.copy_(torch.where(ok_t, x_cand, x_t))
                    st_t.add_(ok_t.to(dtype=torch.int64))
                    ws_t.copy_(torch.where(ok_t, ws_cand_dt, ws_t))
                    if same_dt:
                        p.copy_(torch.where(ok_t, y_next, p))
                    else:
                        p.copy_(torch.where(ok_t, y_next, y_t).to(dtype=p.dtype))
            # Neon P2-2: Gate group["step"] on group_all_finite via 0-sync on-device int64 tensor
            # so skipped NaN/Inf steps never advance group["step"] and incur 0 host syncs.
            group["step"] = _normalize_muon_step_tensor(group.get("step", 0), first_dev)
            group["step"].add_(group_all_finite.to(dtype=torch.int64))
            group["train_mode"] = True

        return loss


def build_sota_optimizer(
    model: nn.Module,
    *,
    optimizer_type: str = "adamw_fused",
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    router_lr_scale: float = 1.0 / 3.0,
    cfg: BlackwellRuntimeConfig | None = None,
    muon_momentum: float = 0.95,
    muon_ns_steps: int = 5,
    muon_lr_scale: float = 1.0,
    muon_rms_match_adamw: bool = True,
    sf_warmup_steps: int = 0,
    sf_beta1: float = 0.9,
    sf_beta2: float = 0.95,
) -> torch.optim.Optimizer:
    """Fábrica oficial SOTA: `adamw_fused`, `muon_hybrid` (NS-5) o `schedule_free_adamw`."""
    kind = str(optimizer_type).strip().lower()
    if kind == "adamw_fused":
        base_cfg = cfg or BlackwellRuntimeConfig()
        rt_cfg = BlackwellRuntimeConfig(
            precision_mode=base_cfg.precision_mode,
            compile_mode=base_cfg.compile_mode,
            use_triton_fused_ops=base_cfg.use_triton_fused_ops,
            use_fused_adamw=base_cfg.use_fused_adamw,
            use_pinned_prefetch=base_cfg.use_pinned_prefetch,
            router_lr_scale=router_lr_scale,
            vram_fraction_per_worker=base_cfg.vram_fraction_per_worker,
            allocator_conf=base_cfg.allocator_conf,
            cuda_arch_list=base_cfg.cuda_arch_list,
            deterministic=base_cfg.deterministic,
        )
        return build_optimizer(model, lr=lr, weight_decay=weight_decay, cfg=rt_cfg)

    if kind == "muon_hybrid":
        # V15 #1934 + [ROI #4]: hard-lock pure IEEE FP32 Newton-Schulz (never BF16 NS!)
        use_bf16_ns = False
        return MuonHybridOptimizer(
            model,
            lr=lr,
            weight_decay=weight_decay,
            momentum=muon_momentum,
            ns_steps=muon_ns_steps,
            router_lr_scale=router_lr_scale,
            muon_lr_scale=muon_lr_scale,
            rms_match_adamw=muon_rms_match_adamw,
            use_bf16_ns=use_bf16_ns,
            strict_v15_fp32=True,
        )

    if kind == "schedule_free_adamw":
        return ScheduleFreeAdamW(
            model,
            lr=lr,
            betas=(sf_beta1, sf_beta2),
            weight_decay=weight_decay,
            warmup_steps=sf_warmup_steps,
            router_lr_scale=router_lr_scale,
        )

    raise ValueError(f"optimizer_type inválido {optimizer_type!r}; válidos: {SOTA_OPTIMIZER_TYPES}")


# ---------------------------------------------------------------------------
# 5. Ensamblado determinista por rangos de 3+ semillas (Rank Ensemble Builder)
# ---------------------------------------------------------------------------


def _rank_transform_1d(values: np.ndarray, *, method: RankEnsembleMethod) -> np.ndarray:
    """Transformación determinista por rangos (con empates promediados y seguridad NaN)."""
    arr = np.asarray(values, dtype=np.float64)
    out = np.full(arr.shape, np.nan, dtype=np.float64)
    finite_mask = np.isfinite(arr)
    n_valid = int(np.sum(finite_mask))
    if n_valid == 0:
        return out
    if n_valid == 1:
        out[finite_mask] = 0.0
        return out

    valid_vals = arr[finite_mask]
    if float(np.ptp(valid_vals)) <= 0.0:
        out[finite_mask] = 0.0
        return out

    ranks = average_ranks(valid_vals)  # 1..n_valid, determinista vía mergesort
    if method == "rank_zscore":
        centered = ranks - float(np.mean(ranks))
        std = float(np.std(centered, ddof=0))
        transformed = centered / std if std > 1e-12 else np.zeros_like(centered)
    elif method == "rank_uniform":
        transformed = (ranks - 0.5) / float(n_valid) - 0.5
    elif method == "gaussian_rank":
        u = np.clip((ranks - 0.5) / float(n_valid), 1e-6, 1.0 - 1e-6)
        transformed = stats.norm.ppf(u)
    else:
        raise ValueError(f"method inválido para rank ensemble: {method!r}")

    out[finite_mask] = transformed
    return out


def _as_numpy_float64(item: np.ndarray | torch.Tensor) -> np.ndarray:
    if isinstance(item, torch.Tensor):
        return item.detach().cpu().numpy().astype(np.float64, copy=False)
    return np.asarray(item, dtype=np.float64)


def rank_ensemble_predictions(
    seed_predictions: Sequence[np.ndarray | torch.Tensor],
    *,
    bounds: Sequence[tuple[int, int]] | None = None,
    weights: Sequence[float] | None = None,
    method: RankEnsembleMethod = "rank_zscore",
) -> np.ndarray:
    """Combina predicciones de múltiples semillas por rangos transversales deterministas.

    Soporta paneles 2D `[T, N]` (una sesión por fila) o vectores apilados 1D `[M]` con `bounds`
    (o una sola sesión 1D si `bounds=None`). Invariante a escalas arbitrarias entre semillas y
    tolerante a `NaN` parciales.
    """
    if len(seed_predictions) == 0:
        raise ValueError("seed_predictions no puede estar vacío")

    arrays = [_as_numpy_float64(p) for p in seed_predictions]
    ref_shape = arrays[0].shape
    if any(a.shape != ref_shape for a in arrays[1:]):
        raise ValueError(f"Todas las semillas deben compartir forma; esperada {ref_shape}")
    if arrays[0].ndim not in (1, 2):
        raise ValueError(f"Se esperan arrays 1D o 2D; recibido ndim={arrays[0].ndim}")

    n_seeds = len(arrays)
    if weights is None:
        w = np.full(n_seeds, 1.0 / float(n_seeds), dtype=np.float64)
    else:
        w = np.asarray(weights, dtype=np.float64)
        if len(w) != n_seeds or np.any(w < 0.0) or float(np.sum(w)) <= 0.0:
            raise ValueError("weights debe tener misma longitud que seed_predictions y suma > 0")
        w = w / float(np.sum(w))

    def _combine_slice(slices: list[np.ndarray]) -> np.ndarray:
        transformed = np.vstack([_rank_transform_1d(s, method=method) for s in slices])  # [S, K]
        finite = np.isfinite(transformed)
        w_mat = np.where(finite, w[:, None], 0.0)
        w_sum = np.sum(w_mat, axis=0)
        safe_vals = np.where(finite, transformed, 0.0)
        num = np.sum(w_mat * safe_vals, axis=0)
        out_slice = np.full(transformed.shape[1], np.nan, dtype=np.float64)
        valid = w_sum > 0.0
        out_slice[valid] = num[valid] / w_sum[valid]
        return out_slice

    if arrays[0].ndim == 2:
        t_len, n_assets = ref_shape
        out = np.empty((t_len, n_assets), dtype=np.float32)
        for t in range(t_len):
            out[t] = _combine_slice([a[t] for a in arrays]).astype(np.float32)
        return out

    # Caso 1D (sesión única o sesiones apiladas con `bounds`)
    seg_bounds = list(bounds) if bounds is not None else [(0, ref_shape[0])]
    out_1d = np.full(ref_shape[0], np.nan, dtype=np.float32)
    for lo, hi in seg_bounds:
        if hi <= lo:
            continue
        out_1d[lo:hi] = _combine_slice([a[lo:hi] for a in arrays]).astype(np.float32)
    return out_1d


def evaluate_rank_ensemble(
    seed_predictions: Sequence[np.ndarray | torch.Tensor],
    targets: np.ndarray | torch.Tensor,
    *,
    bounds: Sequence[tuple[int, int]] | None = None,
    weights: Sequence[float] | None = None,
    method: RankEnsembleMethod = "rank_zscore",
) -> dict[str, Any]:
    """Evalúa Rank IC por semilla frente al ensemble por rangos y mide ganancia + diversidad."""
    y = _as_numpy_float64(targets)
    seeds_np = [_as_numpy_float64(p) for p in seed_predictions]
    ens = rank_ensemble_predictions(seeds_np, bounds=bounds, weights=weights, method=method)

    def _mean_rank_ic(pred: np.ndarray) -> float:
        ics: list[float] = []
        if pred.ndim == 2:
            for t in range(pred.shape[0]):
                mask = np.isfinite(pred[t]) & np.isfinite(y[t])
                if int(np.sum(mask)) >= 3:
                    v = rank_ic_vector(pred[t][mask], y[t][mask])
                    if math.isfinite(v):
                        ics.append(v)
        else:
            seg_bounds = list(bounds) if bounds is not None else [(0, len(pred))]
            for lo, hi in seg_bounds:
                p_s, y_s = pred[lo:hi], y[lo:hi]
                mask = np.isfinite(p_s) & np.isfinite(y_s)
                if int(np.sum(mask)) >= 3:
                    v = rank_ic_vector(p_s[mask], y_s[mask])
                    if math.isfinite(v):
                        ics.append(v)
        return float(np.mean(ics)) if ics else float("nan")

    seed_ics = [_mean_rank_ic(p) for p in seeds_np]
    ens_ic = _mean_rank_ic(ens.astype(np.float64))
    mean_seed_ic = float(np.nanmean(seed_ics))
    max_seed_ic = float(np.nanmax(seed_ics))

    return dict(
        n_seeds=len(seeds_np),
        method=method,
        seed_rank_ics=seed_ics,
        mean_seed_rank_ic=mean_seed_ic,
        max_seed_rank_ic=max_seed_ic,
        ensemble_rank_ic=ens_ic,
        gain_over_mean_seed=ens_ic - mean_seed_ic,
        gain_over_best_seed=ens_ic - max_seed_ic,
    )


__all__ = [
    "DEFAULT_SEARCH_PARAM_NAMES",
    "SOTA_OPTIMIZER_TYPES",
    "FitEpochDecision",
    "FitRegime",
    "MuonHybridOptimizer",
    "OptimalFitConfig",
    "OptimalFitController",
    "ParamKind",
    "ParamSpec",
    "RankEnsembleMethod",
    "ScheduleFreeAdamW",
    "SearchSpaceSpec",
    "TPEHyperbandAutoTuner",
    "TrialContext",
    "TrialPruned",
    "TrialRecord",
    "append_audit_record",
    "build_sota_optimizer",
    "check_parameter_sensitivity_cliff",
    "compute_multiplicity_haircut",
    "evaluate_rank_ensemble",
    "rank_ensemble_predictions",
    "read_audit_ledger",
    "shrink_and_perturb",
    "validate_purged_validation_split",
    "zeropower_via_newtonschulz5",
]

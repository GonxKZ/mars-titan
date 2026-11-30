"""Catalogue of the V13 rivals: what each one is, what it reads and how it is built."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from mars_titan.models.rivals_v13.data import INPUTS_DESCRIPTION

if TYPE_CHECKING:
    from mars_titan.models.rivals_v13.engine import Rival, RunContext

ORIGIN_OFFICIAL = "oficial"
ORIGIN_OWN = "propio"
OHLCV_INPUTS = "velas diarias OHLCV crudas por acción (más importe = precio medio x volumen)"


@dataclass(frozen=True)
class RivalSpec:
    name: str  # name on the command line
    rival_id: str  # identifier written in archives and receipts
    family: str
    origin: str
    reference: str
    inputs: str = INPUTS_DESCRIPTION
    output_units: str = "return"  # "return": native return units; "score": scaled on validation
    normalize: str = "none"  # "robust_train": median/MAD fitted on train sessions
    defaults: dict[str, Any] = field(default_factory=dict)


def _window(name: str, rival_id: str, model_name: str, reference: str) -> RivalSpec:
    return RivalSpec(
        name=name,
        rival_id=rival_id,
        family="window_torch",
        origin=ORIGIN_OWN,
        reference=reference,
        defaults=dict(model_name=model_name),
    )


_SPECS: tuple[RivalSpec, ...] = (
    RivalSpec(
        name="zero",
        rival_id="Zero",
        family="zero",
        origin=ORIGIN_OWN,
        reference="control nulo (predicción 0)",
        inputs="ninguna",
    ),
    RivalSpec(
        name="ridge",
        rival_id="Ridge",
        family="ridge",
        origin=ORIGIN_OWN,
        reference="regresión ridge transversal (misma receta que RidgeCrossSectionBaseline)",
        output_units="score",
    ),
    RivalSpec(
        name="boosting",
        rival_id="Boosting",
        family="boosting",
        origin=ORIGIN_OWN,
        reference="árboles potenciados por gradiente de scikit-learn (HistGradientBoosting)",
        output_units="score",
    ),
    RivalSpec(
        name="lightgbm",
        rival_id="LightGBM",
        family="lightgbm",
        origin=ORIGIN_OFFICIAL,
        reference="biblioteca oficial LightGBM con los hiperparámetros del benchmark Alpha158 "
        "de Qlib (microsoft/qlib)",
        output_units="score",
    ),
    RivalSpec(
        name="xgboost",
        rival_id="XGBoost",
        family="xgboost",
        origin=ORIGIN_OFFICIAL,
        reference="biblioteca oficial XGBoost con los hiperparámetros del benchmark Alpha158 "
        "de Qlib (microsoft/qlib)",
        output_units="score",
    ),
    _window("dlinear", "DLinear", "dlinear", "Zeng et al., AAAI 2023 (reimplementación)"),
    _window("lstm", "LSTM", "lstm", "LSTM causal (referencia del entregable 2)"),
    _window("gru", "GRU", "gru", "GRU causal (referencia del entregable 2)"),
    _window(
        "transformer",
        "CompactTransformer",
        "transformer",
        "Transformer causal compacto (referencia del entregable 2)",
    ),
    _window(
        "master",
        "MASTER_CrossStock",
        "master",
        "Li et al., AAAI 2024 (reimplementación propia con atención por hitos)",
    ),
    _window(
        "itransformer", "iTransformer", "itransformer", "Liu et al., ICLR 2024 (reimplementación)"
    ),
    _window("patchtst", "PatchTST", "patchtst", "Nie et al., ICLR 2023 (reimplementación)"),
    _window("timemixer", "TimeMixer", "timemixer", "Wang et al., ICLR 2024 (reimplementación)"),
    _window("mambastock", "MambaStock", "mambastock", "Shi, 2024 (reimplementación en PyTorch)"),
    RivalSpec(
        name="master_official",
        rival_id="MASTER_Official",
        family="master_official",
        origin=ORIGIN_OFFICIAL,
        reference="SJTU-DMTai/MASTER (AAAI 2024), clase MASTER de master.py sin modificar",
        output_units="score",
        normalize="robust_train",
    ),
    RivalSpec(
        name="kronos_zeroshot",
        rival_id="Kronos_ZeroShot",
        family="kronos_zeroshot",
        origin=ORIGIN_OFFICIAL,
        reference="shiyu-coder/Kronos (AAAI 2026) con pesos oficiales NeoQuasar, sin ajuste",
        inputs=OHLCV_INPUTS,
        output_units="score",
    ),
    RivalSpec(
        name="kronos_finetune",
        rival_id="Kronos_FineTuned",
        family="kronos_finetune",
        origin=ORIGIN_OFFICIAL,
        reference="shiyu-coder/Kronos (AAAI 2026), ajuste fino del predictor (receta oficial)",
        inputs=OHLCV_INPUTS,
        output_units="score",
    ),
)
SPECS: dict[str, RivalSpec] = {spec.name: spec for spec in _SPECS}
RIVAL_NAMES: tuple[str, ...] = tuple(SPECS)


def get_spec(name: str) -> RivalSpec:
    key = str(name).strip().lower()
    if key not in SPECS:
        raise ValueError(f"unknown rival {name!r}; valid: {', '.join(RIVAL_NAMES)}")
    return SPECS[key]


def build_rival(spec: RivalSpec, ctx: RunContext) -> Rival:
    """Create the rival; each family imports only what it needs."""
    if spec.family == "window_torch":
        from mars_titan.models.rivals_v13.torch_rivals import WindowTorchRival

        return WindowTorchRival(ctx)
    if spec.family == "master_official":
        from mars_titan.models.rivals_v13.master_official import MasterOfficialRival

        return MasterOfficialRival(ctx)
    if spec.family == "zero":
        from mars_titan.models.rivals_v13.tabular import ZeroRival

        return ZeroRival(ctx)
    if spec.family == "ridge":
        from mars_titan.models.rivals_v13.tabular import RidgeRival

        return RidgeRival(ctx)
    if spec.family == "boosting":
        from mars_titan.models.rivals_v13.tabular import BoostingRival

        return BoostingRival(ctx)
    if spec.family == "lightgbm":
        from mars_titan.models.rivals_v13.tabular import LightGBMRival

        return LightGBMRival(ctx)
    if spec.family == "xgboost":
        from mars_titan.models.rivals_v13.tabular import XGBoostRival

        return XGBoostRival(ctx)
    if spec.family == "kronos_zeroshot":
        from mars_titan.models.rivals_v13.kronos import KronosZeroShotRival

        return KronosZeroShotRival(ctx)
    if spec.family == "kronos_finetune":
        from mars_titan.models.rivals_v13.kronos import KronosFineTuneRival

        return KronosFineTuneRival(ctx)
    raise ValueError(f"no builder for the rival family {spec.family!r}")

"""M2 por error maduro y M3 compuesta, con tres índices nativos y consulta deduplicada.

M2 y M3 comparten capacidad, cupos 50/25/25, ofertas, reservorio y recientes. Solo cambia la
puntuación del índice selectivo: el error absoluto en M2 y la combinación congelada de
`write_scores` en M3.
"""

import hashlib
import json
import math
import struct
from dataclasses import asdict, dataclass
from pathlib import Path

from . import native_memory_archive, write_scores

_ROLES = ("reservoir", "selective", "recent")
_CODE = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
_MAX_ARCHIVE = 2 * 1024**2


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _integer(value, minimum, maximum):
    return type(value) is int and minimum <= value <= maximum


def _same(value, expected):
    if type(value) is not type(expected):
        return False
    if isinstance(expected, dict):
        return value.keys() == expected.keys() and all(
            _same(value[key], child) for key, child in expected.items()
        )
    return value == expected


def _ordered_ids(values, maximum):
    return (
        type(values) is list
        and len(values) <= maximum
        and all(_integer(value, 1, 2**63 - 1) for value in values)
        and values == sorted(set(values))
    )


def _record_bytes(record):
    return struct.pack(
        "<Qqqq128fdd??",
        record.id,
        record.decision_at,
        record.available_at,
        record.maturity_at,
        *record.key,
        *record.value,
        record.reward,
        record.label,
        record.reward_valid,
        record.label_valid,
    )


def _quotas(capacity):
    numerators = (2 * capacity, capacity, capacity)
    result = [value // 4 for value in numerators]
    order = sorted(range(3), key=lambda index: (-(numerators[index] % 4), index))
    for index in order[: capacity - sum(result)]:
        result[index] += 1
    return dict(zip(_ROLES, result, strict=True))


def _budget(config):
    return (
        _integer(config.capacity, 4, 1024)
        and _integer(config.seed, 0, 2**64 - 1)
        and _integer(config.max_working_bytes, 1, 64 * 1024**2)
    )


@dataclass(frozen=True)
class MatureErrorConfig:
    """Un único B_mem para los cupos 50/25/25, con M desactivado."""

    capacity: int = 1024
    seed: int = 73
    max_working_bytes: int = 64 * 1024**2

    def __post_init__(self):
        if not _budget(self):
            raise ValueError("La capacidad, semilla o presupuesto de M2 no son válidos")

    @property
    def quotas(self):
        return _quotas(self.capacity)


@dataclass(frozen=True)
class CompositeScoreConfig:
    """M3 con el mismo B_mem, cupos y semilla que M2 y escalas congeladas de entrenamiento."""

    scalers: write_scores.WriteScalers
    capacity: int = 1024
    seed: int = 73
    max_working_bytes: int = 64 * 1024**2
    weights: tuple = write_scores.WEIGHTS

    def __post_init__(self):
        weights = self.weights
        if (
            not _budget(self)
            or type(self.scalers) is not write_scores.WriteScalers
            or type(weights) is not tuple
            or len(weights) != 3
            or any(type(w) is not float or not math.isfinite(w) or w < 0 for w in weights)
            or abs(sum(weights) - 1.0) > 1e-12
        ):
            raise ValueError("M3 necesita capacidad, semilla, escalas y pesos válidos")

    @property
    def quotas(self):
        return _quotas(self.capacity)


_POLICIES = {
    MatureErrorConfig: ("episodic_m2_three_index_v1", "absolute_emitted_mature_error_fp64"),
    CompositeScoreConfig: (
        "episodic_m3_three_index_v1",
        "weighted_normalized_mature_error_anomaly_relevance_fp64",
    ),
}
# Campos del recibo que solo registra M3: componentes ofrecidos y cambios del selectivo.
_M3_RECEIPT = {
    "components",
    "selective_new_ids",
    "selective_rejected_ids",
    "selective_evicted_ids",
}


class MatureErrorBank:
    """Proponer copias del reservorio, top por puntuación y recientes sin publicar.

    Con `MatureErrorConfig` es M2. Con `CompositeScoreConfig` es M3 y conserva además los
    componentes sin normalizar de cada episodio retenido para volver a comprobar su selección.
    """

    def __init__(self, native, config, *, codec_id, world, partition, fold):
        if (
            type(config) not in _POLICIES
            or not isinstance(codec_id, str)
            or len(codec_id) != 64
            or any(char not in "0123456789abcdef" for char in codec_id)
            or any(
                not isinstance(value, str) or not 1 <= len(value) <= 128
                for value in (world, partition, fold)
            )
        ):
            raise ValueError("M2 necesita configuración y ámbito identificados")
        self._native, self.config, self._codec_id = native, config, codec_id
        self._scope = dict(world=world, partition=partition, fold=fold)
        self._config_values = asdict(config)
        self._composite = type(config) is CompositeScoreConfig
        self._check_budget(0)
        recipe, score = _POLICIES[type(config)]
        identity = dict(
            schema_version=1,
            recipe=recipe,
            config=asdict(config),
            scope=self._scope,
            codec_id=codec_id,
            quotas=config.quotas,
            allocation="integer_largest_remainders_2_1_1_role_order",
            native_sha256=native.binary_sha256,
            native_torch_version=native.torch_version,
            native_schema_version=2,
            code_sha256=_CODE,
            archive_validation_sha256=hashlib.sha256(
                Path(native_memory_archive.__file__).read_bytes()
            ).hexdigest(),
            reservoir="native_v2_mt19937_64_seed_only",
            score=score,
            selection="highest_score_then_lowest_mature_ordinal",
            recent="latest_mature_ordinals",
            cm_m="disabled",
            key_width=64,
            value_width=64,
            duplicate_storage="physical_slots_counted_union_checked_bitwise",
            budget_version=2,
        )
        if self._composite:
            identity.update(
                write_score=write_scores.declaration(),
                write_scores_sha256=hashlib.sha256(
                    Path(write_scores.__file__).read_bytes()
                ).hexdigest(),
                scalers_sha256=config.scalers.fingerprint(),
            )
        self._identity_json = _canonical(identity)
        self._indices = {}
        for role, capacity in config.quotas.items():
            scope = native.MemoryScope()
            scope.world, scope.partition, scope.fold = world, partition, fold
            scope.representation = self.fingerprint() + "/" + role
            self._indices[role] = native.EpisodicMemory(scope, config.seed, capacity, 2)
        # En M3, componentes sin normalizar de cada episodio retenido en U, S o R.
        self._scores, self._receipt, self._features = {}, None, {}

    def identity(self):
        return json.loads(self._identity_json)

    def fingerprint(self):
        return hashlib.sha256(self._identity_json.encode()).hexdigest()

    def estimated_bytes(self, incoming):
        if not _integer(incoming, 0, 8192):
            raise ValueError("El lote M2 debe contener como máximo 8192 candidatos")
        # Reserva conjunta para estados viejo/nuevo, archivos, normalización y objetos.
        return 16 * 1024**2 + 4096 * (incoming + 2 * self.config.capacity)

    def _check_budget(self, incoming):
        if type(self.config) not in _POLICIES or not _same(
            asdict(self.config), self._config_values
        ):
            raise ValueError("La configuración M2 cambió fuera de su identidad")
        if self.estimated_bytes(incoming) > self.config.max_working_bytes:
            raise ValueError("La propuesta M2 supera el presupuesto conjunto de memoria")

    def _new(self):
        return type(self)(self._native, self.config, codec_id=self._codec_id, **self._scope)

    def _records(self):
        by_role, unique = {}, {}
        for role in _ROLES:
            by_role[role] = self._indices[role].retained_records()
            for record in by_role[role]:
                if not record.label_valid or record.reward_valid:
                    raise ValueError("M2 conserva etiquetas maduras y no recompensas")
                previous = unique.get(record.id)
                if previous is not None and _record_bytes(previous) != _record_bytes(record):
                    raise ValueError("Las copias de un episodio no conservan los mismos bits")
                unique[record.id] = record
        return by_role, unique

    @property
    def seen(self):
        return self._indices["reservoir"].seen

    @property
    def size(self):
        return len(self.records())

    @property
    def receipt(self):
        if self._receipt is None:
            return None
        self._check_receipt_shape(self._receipt)
        return json.loads(_canonical(self._receipt))

    @property
    def selective_scores(self):
        return dict(self._scores)

    @property
    def write_features(self):
        """Componentes M3 sin normalizar por episodio retenido. Vacío en M2."""
        return {key: list(value) for key, value in self._features.items()}

    def _score(self, raw):
        e, a, r, _ = write_scores.normalized(self.config.scalers, raw)
        return write_scores.score(self.config.weights, e, a, r)

    def _check_features(self, unique):
        """M3: componentes de cada retenido y selectivo igual al mejor de los retenidos."""
        features = self._features
        if not isinstance(features, dict) or set(features) != set(unique):
            raise ValueError("M3 no conserva los componentes de cada episodio retenido")
        for raw in features.values():
            if (
                type(raw) is not list
                or len(raw) != 4
                or any(type(v) is not float or not math.isfinite(v) or v < 0 for v in raw[:2])
                or (
                    raw[2] is not None
                    and (type(raw[2]) is not float or not math.isfinite(raw[2]) or raw[2] < 0)
                )
                or type(raw[3]) is not bool
            ):
                raise ValueError("Los componentes M3 de un episodio no son válidos")
        scores = {key: self._score(raw) for key, raw in features.items()}
        top = sorted(scores, key=lambda key: (-scores[key], key))[: self.config.quotas["selective"]]
        # `_verify` ya exige que las claves de `_scores` sean los IDs del selectivo.
        if self._scores != {key: scores[key] for key in top}:
            raise ValueError("El índice selectivo M3 no conserva las mayores puntuaciones")

    def index_ids(self):
        by_role, _ = self._records()
        return {role: tuple(sorted(row.id for row in rows)) for role, rows in by_role.items()}

    def records(self):
        self._check_budget(0)
        _, unique = self._records()
        return [unique[key] for key in sorted(unique)]

    def _verify(self):
        self._check_budget(0)
        headers = [self._indices[role].snapshot_metadata() for role in _ROLES]
        if any(value != headers[0] for value in headers[1:]):
            raise ValueError("Los tres índices no conservan el mismo cursor maduro")
        header = headers[0]
        by_role, unique = self._records()
        if any(
            len(by_role[role]) != min(header["seen"], quota)
            for role, quota in self.config.quotas.items()
        ):
            raise ValueError("La ocupación de M2 no corresponde a sus cupos")
        if (
            not isinstance(self._scores, dict)
            or set(self._scores) != {row.id for row in by_role["selective"]}
            or any(
                type(key) is not int
                or type(value) is not float
                or not math.isfinite(value)
                or value < 0
                for key, value in self._scores.items()
            )
            or (header["seen"] and max(row.id for row in by_role["recent"]) != header["last_id"])
        ):
            raise ValueError("Las puntuaciones o la recencia de M2 no son coherentes")
        if self._composite:
            self._check_features(unique)
        elif self._features:
            raise ValueError("M2 no conserva componentes de M3")
        if not header["seen"]:
            if self._receipt is not None:
                raise ValueError("Un banco vacío no admite un recibo de ofertas")
        else:
            self._check_receipt(header, by_role, unique)
        return header, by_role, unique

    def _check_receipt_shape(self, receipt):
        fields = {
            "before_seen",
            "after_seen",
            "last_id",
            "confirmed_at",
            "offered_ids",
            "retained_ids",
            "index_ids",
            "physical_slots",
            "unique_episodes",
            "duplicate_slots",
            "index_offers",
            "score_evaluations",
            "estimated_peak_bytes",
            "before_ids",
            "new_unique_ids",
            "evicted_ids",
            "native_archive_bytes",
        }
        if type(receipt) is not dict or set(receipt) != fields | (
            _M3_RECEIPT if self._composite else set()
        ):
            raise ValueError("El recibo de M2 no conserva su esquema")
        integer_fields = fields - {
            "offered_ids",
            "retained_ids",
            "index_ids",
            "before_ids",
            "new_unique_ids",
            "evicted_ids",
            "native_archive_bytes",
        }
        if any(not _integer(receipt[name], 0, 2**63 - 1) for name in integer_fields):
            raise ValueError("El recibo de M2 necesita contadores enteros")
        for name in ("offered_ids", "retained_ids", "before_ids", "new_unique_ids", "evicted_ids"):
            maximum = 8192 if name == "offered_ids" else self.config.capacity
            if not _ordered_ids(receipt[name], maximum):
                raise ValueError("El recibo de M2 contiene IDs inválidos")
        indices, sizes = receipt["index_ids"], receipt["native_archive_bytes"]
        if (
            type(indices) is not dict
            or set(indices) != set(_ROLES)
            or any(
                not _ordered_ids(indices[role], quota) for role, quota in self.config.quotas.items()
            )
            or type(sizes) is not dict
            or set(sizes) != set(_ROLES)
            or any(not _integer(size, 1, _MAX_ARCHIVE) for size in sizes.values())
        ):
            raise ValueError("Los índices o tamaños de archivo de M2 no son válidos")
        if self._composite:
            self._check_components_shape(receipt)

    def _check_components_shape(self, receipt):
        quota = self.config.quotas["selective"]
        rows = receipt["components"]
        if (
            type(rows) is not list
            or not 1 <= len(rows) <= 8192
            or any(
                type(row) is not list
                or len(row) != 6
                or not _integer(row[0], 1, 2**63 - 1)
                or any(type(v) is not float or not 0 <= v <= 1 for v in row[1:5])
                or not _integer(row[5], 0, 3)
                for row in rows
            )
            or [row[0] for row in rows] != receipt["offered_ids"]
            or not _ordered_ids(receipt["selective_new_ids"], quota)
            or not _ordered_ids(receipt["selective_evicted_ids"], quota)
            or not _ordered_ids(receipt["selective_rejected_ids"], 8192)
        ):
            raise ValueError("Los componentes del recibo M3 no son válidos")

    def _check_receipt(self, header, by_role, unique):
        receipt = self._receipt
        self._check_receipt_shape(receipt)
        offered, retained, before = map(
            set,
            (
                receipt["offered_ids"],
                receipt["retained_ids"],
                receipt["before_ids"],
            ),
        )
        index_ids = {role: sorted(row.id for row in rows) for role, rows in by_role.items()}
        slots = sum(map(len, by_role.values()))
        if (
            receipt["after_seen"] != header["seen"]
            or receipt["last_id"] != header["last_id"]
            or receipt["confirmed_at"] != header["confirmed_at"]
            or not offered
            or receipt["offered_ids"][-1] != header["last_id"]
            or receipt["after_seen"] - receipt["before_seen"] != len(offered)
            or not max(min(receipt["before_seen"], q) for q in self.config.quotas.values())
            <= len(before)
            <= min(receipt["before_seen"], self.config.capacity)
            or (before and max(before) >= receipt["offered_ids"][0])
            or not retained <= before | offered
            or retained != set(unique)
            or _canonical(receipt["index_ids"]) != _canonical(index_ids)
            or index_ids["recent"] != sorted(before | offered)[-self.config.quotas["recent"] :]
            or receipt["physical_slots"] != slots
            or receipt["unique_episodes"] != len(unique)
            or receipt["duplicate_slots"] != slots - len(unique)
            or receipt["index_offers"] != 3 * len(offered)
            or receipt["score_evaluations"] != len(offered)
            or receipt["new_unique_ids"] != sorted(retained - before)
            or receipt["evicted_ids"] != sorted(before - retained)
            or receipt["estimated_peak_bytes"] != self.estimated_bytes(len(offered))
            or receipt["estimated_peak_bytes"] > self.config.max_working_bytes
        ):
            raise ValueError("El recibo de M2 no concilia con sus índices y ofertas")
        if self._composite:
            self._check_selective_changes(receipt, offered, index_ids["selective"])

    def _check_selective_changes(self, receipt, offered, selective):
        """Admitidos, rechazados y expulsados del selectivo, y puntuaciones de las ofertas."""
        selective, quota = set(selective), self.config.quotas["selective"]
        new, evicted = set(receipt["selective_new_ids"]), set(receipt["selective_evicted_ids"])
        before = min(receipt["before_seen"], quota)
        weights = self.config.weights
        if (
            new != offered & selective
            or set(receipt["selective_rejected_ids"]) != offered - selective
            or evicted & (selective | offered)
            or not evicted <= set(receipt["before_ids"])
            or len(selective) != before + len(new) - len(evicted)
            or any(
                row[4] != write_scores.score(weights, *row[1:4])
                or (row[0] in self._features and row[1:6] != self._components(row[0]))
                for row in receipt["components"]
            )
        ):
            raise ValueError("El recibo M3 no concilia sus admisiones, rechazos y expulsiones")

    def _components(self, key):
        e, a, r, mask = write_scores.normalized(self.config.scalers, self._features[key])
        return [e, a, r, write_scores.score(self.config.weights, e, a, r), mask]

    def snapshot(self):
        self._verify()
        indices = {role: self._indices[role].snapshot_bytes() for role in _ROLES}
        if self._receipt is not None and self._receipt["native_archive_bytes"] != {
            role: len(value) for role, value in indices.items()
        }:
            raise ValueError("El recibo no conserva los bytes de sus tres archivos")
        result = dict(
            identity=self.identity(),
            indices=indices,
            scores=dict(self._scores),
            receipt=self.receipt,
        )
        if self._composite:
            result["features"] = self.write_features
        return result

    def restore(self, payload):
        fields = {"identity", "indices", "scores", "receipt"}
        if self._composite:
            fields.add("features")
        if (
            not isinstance(payload, dict)
            or set(payload) != fields
            or not _same(payload["identity"], self.identity())
            or not isinstance(payload["indices"], dict)
            or set(payload["indices"]) != set(_ROLES)
            or any(
                not isinstance(value, bytes) or not 1 <= len(value) <= _MAX_ARCHIVE
                for value in payload["indices"].values()
            )
            or not isinstance(payload["scores"], dict)
            or len(payload["scores"]) > self.config.quotas["selective"]
            or (
                self._composite
                and (
                    not isinstance(payload["features"], dict)
                    or len(payload["features"]) > self.config.capacity
                )
            )
        ):
            raise ValueError("El snapshot no corresponde al contrato compuesto de M2")
        if payload["receipt"] is not None:
            self._check_receipt_shape(payload["receipt"])
        # Reservar las copias codificadas y dos materializaciones de los storages.
        available = (
            self.config.max_working_bytes
            - self.estimated_bytes(0)
            - sum(map(len, payload["indices"].values()))
        )
        native_memory_archive.verify_memory_archives(
            payload["indices"], self.config.quotas, max_expanded_bytes=max(available // 2, 0)
        )
        candidate = self._new()
        for role in _ROLES:
            candidate._indices[role].restore_bytes(payload["indices"][role])
        candidate._scores = dict(payload["scores"])
        if self._composite:
            candidate._features = {
                key: list(value) if isinstance(value, (list, tuple)) else value
                for key, value in payload["features"].items()
            }
        candidate._receipt = json.loads(_canonical(payload["receipt"]))
        candidate._verify()
        if candidate._receipt is not None and candidate._receipt["native_archive_bytes"] != {
            role: len(payload["indices"][role]) for role in _ROLES
        }:
            raise ValueError("El recibo no conserva los bytes de sus tres archivos")
        return candidate

    def propose(self, incoming, *, errors, confirmed_at, features=None):
        """Ofrecer cada candidato maduro a los tres índices sobre una copia del banco.

        `errors` es el error firmado `etiqueta - predicción emitida`. M3 recibe además los
        `DecisionFeatures` de cada candidato, conocidos en el corte de su decisión.
        """
        if not isinstance(incoming, (list, tuple)) or not 1 <= len(incoming) <= 8192:
            raise ValueError("La propuesta M2 necesita entre 1 y 8192 candidatos")
        self._check_budget(len(incoming))
        header, old_indices, before = self._verify()
        identifiers = [row.id for row in incoming]
        if (
            not _integer(confirmed_at, 0, 2**63 - 1)
            or not isinstance(errors, dict)
            or set(errors) != set(identifiers)
            or any(
                type(key) is not int or type(value) is not float or not math.isfinite(value)
                for key, value in errors.items()
            )
            or any(not row.label_valid or row.reward_valid for row in incoming)
        ):
            raise ValueError("Falta el error financiero finito de cada candidato maduro")
        if self._composite != (features is not None) or (
            features is not None
            and (not isinstance(features, dict) or set(features) != set(identifiers))
        ):
            raise ValueError("M3 necesita los rasgos de cada candidato y M2 no los admite")
        self._indices["reservoir"].validate_batch(incoming, confirmed_at)
        if self._composite:
            raw = {key: write_scores.raw_components(errors[key], features[key]) for key in errors}
            offered = {key: self._score(value) for key, value in raw.items()}
        else:
            offered = {key: abs(value) for key, value in errors.items()}
        scores = {**self._scores, **offered}
        selective = sorted(scores, key=lambda key: (-scores[key], key))[
            : self.config.quotas["selective"]
        ]
        recent = sorted([row.id for row in old_indices["recent"]] + identifiers)[
            -self.config.quotas["recent"] :
        ]
        candidate = self.restore(self.snapshot())
        for row in incoming:
            candidate._indices["reservoir"].write(row, confirmed_at)
        candidate._indices["selective"].retain_batch(incoming, sorted(selective), confirmed_at)
        candidate._indices["recent"].retain_batch(incoming, recent, confirmed_at)
        candidate._scores = {key: scores[key] for key in sorted(selective)}
        by_role, retained = candidate._records()
        if self._composite:
            known = {**self._features, **raw}
            candidate._features = {key: known[key] for key in sorted(retained)}
        slots = sum(map(len, by_role.values()))
        candidate._receipt = dict(
            before_seen=header["seen"],
            after_seen=header["seen"] + len(incoming),
            last_id=identifiers[-1],
            confirmed_at=confirmed_at,
            offered_ids=identifiers,
            before_ids=sorted(before),
            retained_ids=sorted(retained),
            index_ids={role: sorted(row.id for row in rows) for role, rows in by_role.items()},
            physical_slots=slots,
            unique_episodes=len(retained),
            duplicate_slots=slots - len(retained),
            index_offers=3 * len(incoming),
            score_evaluations=len(incoming),
            new_unique_ids=sorted(retained.keys() - before.keys()),
            evicted_ids=sorted(before.keys() - retained.keys()),
            estimated_peak_bytes=self.estimated_bytes(len(incoming)),
            native_archive_bytes={
                role: len(candidate._indices[role].snapshot_bytes()) for role in _ROLES
            },
        )
        if self._composite:
            chosen, previous = set(selective), set(self._scores)
            components = []
            for key in identifiers:
                e, a, r, mask = write_scores.normalized(self.config.scalers, raw[key])
                components.append([key, e, a, r, offered[key], mask])
            candidate._receipt.update(
                components=components,
                selective_new_ids=sorted(chosen & set(identifiers)),
                selective_rejected_ids=sorted(set(identifiers) - chosen),
                selective_evicted_ids=sorted(previous - chosen),
            )
        candidate._verify()
        return candidate


TORCH_BANK_MAX_CAPACITY = 4096


@dataclass(frozen=True)
class LiquidZSurpriseConfig:
    """Configuración opt-in de `m3_liquid_zsurprise_v2` (Spec 3E)."""

    capacity: int = 4096
    seed: int = 73
    liquidity_min_quantile: float = write_scores.LIQUIDITY_GATE_QUANTILE
    surprise_clip: float = write_scores.SURPRISE_CLIP
    width_floor: float = write_scores.WIDTH_FLOOR
    liquidity_column: int | None = None

    def __post_init__(self):
        if (
            not _integer(self.capacity, 8, TORCH_BANK_MAX_CAPACITY)
            or not _integer(self.seed, 0, 2**64 - 1)
            or type(self.liquidity_min_quantile) not in (int, float)
            or not math.isfinite(self.liquidity_min_quantile)
            or not 0.0 <= self.liquidity_min_quantile < 1.0
            or type(self.surprise_clip) not in (int, float)
            or not math.isfinite(self.surprise_clip)
            or self.surprise_clip <= 0.0
            or type(self.width_floor) not in (int, float)
            or not math.isfinite(self.width_floor)
            or self.width_floor <= 0.0
            or (
                self.liquidity_column is not None
                and (
                    type(self.liquidity_column) is not int or not -4096 <= self.liquidity_column < 0
                )
            )
        ):
            raise ValueError("La configuración de m3_liquid_zsurprise_v2 no es válida")
        object.__setattr__(self, "liquidity_min_quantile", float(self.liquidity_min_quantile))
        object.__setattr__(self, "surprise_clip", float(self.surprise_clip))
        object.__setattr__(self, "width_floor", float(self.width_floor))

    @property
    def quotas(self):
        return _quotas(self.capacity)

    def identity(self):
        return dict(
            schema_version=1,
            recipe="episodic_m3_liquid_zsurprise_v2",
            **asdict(self),
            quotas=self.quotas,
            liquidity_gate="hard_min_session_liquidity_quantile_before_all_pools",
            surprise="clipped_abs_error_over_width80_plus_floor",
        )


@dataclass(frozen=True)
class EpisodeCandidate:
    """Candidato maduro ligero sin dependencia del enlace nativo C++."""

    id: int
    decision_at: int
    available_at: int
    maturity_at: int
    key: list[float]
    value: list[float]
    label: float
    label_valid: bool = True
    reward_valid: bool = False
    reward: float = 0.0


class TorchEpisodeSnapshot:
    """Instantánea inmutable GPU/CPU para `bank_backend='torch_gpu_v1'` (hasta 4096 episodios)."""

    def __init__(
        self,
        *,
        keys,
        values,
        labels,
        ids,
        decision_at,
        available_at,
        maturity_at,
        cutoff,
        codec_id,
        context_id,
        dtype,
        device,
        max_capacity=TORCH_BANK_MAX_CAPACITY,
    ):
        import torch

        if (
            not isinstance(codec_id, str)
            or len(codec_id) != 64
            or any(c not in "0123456789abcdef" for c in codec_id)
            or not isinstance(context_id, str)
            or len(context_id) != 64
            or any(c not in "0123456789abcdef" for c in context_id)
            or not _integer(cutoff, 0, 2**63 - 1)
            or dtype not in (torch.float32, torch.float64)
        ):
            raise ValueError("Metadatos inválidos en TorchEpisodeSnapshot")
        device = torch.device(device)
        count = int(len(ids))
        if not 0 <= count <= max_capacity:
            raise ValueError("TorchEpisodeSnapshot supera la capacidad máxima declarada")
        if count:
            if (ids <= 0).any() or (ids[1:] <= ids[:-1]).any():
                raise ValueError(
                    "Los IDs del banco GPU deben ser positivos y estrictamente crecientes"
                )
            if (
                (available_at < 0)
                | (available_at > decision_at)
                | (decision_at >= maturity_at)
                | (maturity_at > cutoff)
            ).any():
                raise ValueError(
                    "El episodio del banco GPU viola la barrera de maduración al corte"
                )
            norms = keys.double().square().sum(-1)
            if ((norms - 1.0).abs() > 1e-5).any():
                raise ValueError("Las claves del banco GPU deben tener norma unitaria")
        self.codec_id = codec_id
        self.context_id = context_id
        self.cutoff = cutoff
        self.dtype = dtype
        self.device = device
        # Almacenar claves y valores en `device` en FP32/dtype para matmul top-k determinista.
        dev_keys = keys.detach().to(device=device, dtype=torch.float32, copy=True).contiguous()
        dev_values = values.detach().to(device=device, dtype=dtype, copy=True).contiguous()
        dev_labels = labels.detach().to(device=device, dtype=torch.float64, copy=True).contiguous()
        dev_ids = ids.detach().to(device=device, dtype=torch.int64, copy=True).contiguous()
        cpu_dec = decision_at.detach().to(device="cpu", dtype=torch.int64, copy=True).contiguous()
        cpu_avail = (
            available_at.detach().to(device="cpu", dtype=torch.int64, copy=True).contiguous()
        )
        cpu_mat = maturity_at.detach().to(device="cpu", dtype=torch.int64, copy=True).contiguous()
        self._values = (dev_keys, dev_values, dev_labels, dev_ids, cpu_dec, cpu_avail, cpu_mat)
        self._versions = tuple(
            (id(t), t._version, t.shape, t.dtype, t.device, t.requires_grad) for t in self._values
        )

    @property
    def count(self):
        return int(self._values[3].numel())

    def check(self, *, codec_id, context_id, cutoff, dtype, device):
        import torch

        current = tuple(
            (id(t), t._version, t.shape, t.dtype, t.device, t.requires_grad) for t in self._values
        )
        if (
            codec_id != self.codec_id
            or context_id != self.context_id
            or type(cutoff) is not int
            or cutoff != self.cutoff
            or dtype != self.dtype
            or torch.device(device) != self.device
            or current != self._versions
        ):
            raise ValueError("La instantánea GPU ha cambiado o no corresponde al contexto")


class TorchEpisodicBank:
    """Banco episódico determinista FP32 en PyTorch/NumPy (`bank_backend='torch_gpu_v1'`).

    Admite hasta 4096 episodios en GPU o CPU sin invocar el bucle nativo por episodio, y aplica
    la puerta dura de liquidez + sorpresa normalizada por volatilidad de `m3_liquid_zsurprise_v2`.
    """

    def __init__(self, config, *, admission, codec_id, world, partition, fold):
        import numpy as np

        if (
            not isinstance(codec_id, str)
            or len(codec_id) != 64
            or any(c not in "0123456789abcdef" for c in codec_id)
            or any(
                not isinstance(v, str) or not 1 <= len(v) <= 128 for v in (world, partition, fold)
            )
        ):
            raise ValueError("TorchEpisodicBank necesita codec_id y ámbito válidos")
        self.config = config
        self.admission = admission
        self._codec_id = codec_id
        self._scope = dict(world=world, partition=partition, fold=fold)
        self._quotas = (
            config.quotas
            if hasattr(config, "quotas")
            else dict(reservoir=config.capacity, selective=0, recent=0)
        )
        self._reservoir_cap = self._quotas["reservoir"]
        self._selective_cap = self._quotas["selective"]
        self._recent_cap = self._quotas["recent"]
        self._rng = np.random.Generator(np.random.PCG64(int(config.seed)))
        self._seen = 0
        self._eligible_seen = 0
        self._last_confirmed_at = 0
        # Almacenamiento por pool: IDs retenidos + mapa id -> registro normalizado.
        self._reservoir: list[int] = []
        self._selective: dict[int, float] = {}
        self._recent: list[int] = []
        self._store: dict[int, tuple] = {}
        self._receipt: dict | None = None

    @property
    def seen(self):
        return self._seen

    @property
    def size(self):
        return len(self._store)

    @property
    def receipt(self):
        return None if self._receipt is None else json.loads(_canonical(self._receipt))

    @property
    def selective_scores(self):
        return dict(self._selective)

    def index_ids(self):
        return dict(
            reservoir=tuple(sorted(self._reservoir)),
            selective=tuple(sorted(self._selective)),
            recent=tuple(sorted(self._recent)),
        )

    @staticmethod
    def _normalize_key(raw_key):
        import numpy as np

        arr = np.asarray(raw_key, dtype=np.float64)
        if arr.shape != (64,) or not np.isfinite(arr).all():
            raise ValueError("La clave episódica debe tener 64 valores finitos")
        norm = float(np.sqrt(np.dot(arr, arr)))
        if norm <= 1e-12:
            out = np.zeros(64, dtype=np.float32)
            out[-1] = 1.0
            return out
        unit = (arr / norm).astype(np.float32)
        n32 = float(np.sqrt(np.dot(unit.astype(np.float64), unit.astype(np.float64))))
        return (unit.astype(np.float64) / max(n32, 1e-12)).astype(np.float32)

    def _clone(self):
        clone = TorchEpisodicBank(
            self.config,
            admission=self.admission,
            codec_id=self._codec_id,
            **self._scope,
        )
        clone._rng.bit_generator.state = json.loads(json.dumps(self._rng.bit_generator.state))
        clone._seen = self._seen
        clone._eligible_seen = self._eligible_seen
        clone._last_confirmed_at = self._last_confirmed_at
        clone._reservoir = list(self._reservoir)
        clone._selective = dict(self._selective)
        clone._recent = list(self._recent)
        clone._store = dict(self._store)
        clone._receipt = self.receipt
        return clone

    def propose(self, incoming, *, confirmed_at, errors=None, features=None, liquid_surprise=None):
        """Admitir candidatos maduros en copia inmutable aplicando puerta de liquidez en v2."""
        import numpy as np

        if not isinstance(incoming, (list, tuple)) or not 1 <= len(incoming) <= 8192:
            raise ValueError("TorchEpisodicBank necesita entre 1 y 8192 candidatos")
        if not _integer(confirmed_at, 0, 2**63 - 1) or confirmed_at < self._last_confirmed_at:
            raise ValueError("confirmed_at no es válido o retrocede en TorchEpisodicBank")
        candidate = self._clone()
        before_ids = sorted(candidate._store)
        before_selective = set(candidate._selective)
        offered_ids = [int(row.id) for row in incoming]
        if offered_ids != sorted(set(offered_ids)) or offered_ids[0] <= candidate._seen:
            raise ValueError("Los IDs ofrecidos a TorchEpisodicBank deben ser crecientes y nuevos")
        gated_out = []
        admitted_ids = []
        scored = {}
        for row in incoming:
            rid = int(row.id)
            if (
                row.available_at < 0
                or row.available_at > row.decision_at
                or row.decision_at >= row.maturity_at
                or row.maturity_at > confirmed_at
                or not math.isfinite(row.label)
            ):
                raise ValueError(
                    "Un episodio ofrecido a TorchEpisodicBank viola su contrato causal"
                )
            candidate._seen = rid
            if self.admission == "m3_liquid_zsurprise_v2":
                if liquid_surprise is None or rid not in liquid_surprise:
                    raise ValueError(
                        "m3_liquid_zsurprise_v2 necesita metadatos de liquidez/sorpresa"
                    )
                meta = liquid_surprise[rid]
                if meta.liquidity_quantile < self.config.liquidity_min_quantile:
                    gated_out.append(rid)
                    continue
                if errors is None or rid not in errors:
                    raise ValueError("m3_liquid_zsurprise_v2 necesita error firmado por candidato")
                priority = write_scores.vol_normalized_surprise(
                    float(errors[rid]),
                    0.0,
                    meta.width_80,
                    floor=self.config.width_floor,
                    clip=self.config.surprise_clip,
                )
            elif self.admission == "m3":
                if errors is None or features is None or rid not in errors or rid not in features:
                    raise ValueError("M3 necesita error y rasgos por candidato")
                raw = write_scores.raw_components(float(errors[rid]), features[rid])
                e, a, r, _ = write_scores.normalized(self.config.scalers, raw)
                priority = write_scores.score(self.config.weights, e, a, r)
            elif self.admission == "m2":
                if errors is None or rid not in errors:
                    raise ValueError("M2 necesita error firmado por candidato")
                priority = abs(float(errors[rid]))
            else:
                priority = 0.0
            key = self._normalize_key(row.key)
            val = np.asarray(row.value, dtype=np.float32)
            if val.shape != (64,) or not np.isfinite(val).all():
                raise ValueError("El valor episódico debe tener 64 floats finitos")
            record = (
                rid,
                int(row.decision_at),
                int(row.available_at),
                int(row.maturity_at),
                key,
                val.copy(),
                float(row.label),
            )
            candidate._store[rid] = record
            admitted_ids.append(rid)
            scored[rid] = float(priority)
            # Reservorio uniforme (Algoritmo R) sobre candidatos que pasan la puerta.
            idx = candidate._eligible_seen
            candidate._eligible_seen += 1
            if candidate._reservoir_cap > 0:
                if len(candidate._reservoir) < candidate._reservoir_cap:
                    candidate._reservoir.append(rid)
                else:
                    slot = int(candidate._rng.integers(0, idx + 1))
                    if slot < candidate._reservoir_cap:
                        candidate._reservoir[slot] = rid
        # Actualizar selectivo (top prioridad, empate por menor ID) y recientes.
        if candidate._selective_cap > 0 and scored:
            merged = {**candidate._selective, **scored}
            top = sorted(merged, key=lambda key_id: (-merged[key_id], key_id))[
                : candidate._selective_cap
            ]
            candidate._selective = {key_id: merged[key_id] for key_id in sorted(top)}
        if candidate._recent_cap > 0 and admitted_ids:
            candidate._recent = sorted(set(candidate._recent) | set(admitted_ids))[
                -candidate._recent_cap :
            ]
        # Recolectar unión viva y podar registros expulsados de los tres pools.
        alive = set(candidate._reservoir) | set(candidate._selective) | set(candidate._recent)
        candidate._store = {rid: candidate._store[rid] for rid in sorted(alive)}
        candidate._last_confirmed_at = confirmed_at
        after_selective = set(candidate._selective)
        offered_set = set(offered_ids)
        candidate._receipt = dict(
            backend="torch_gpu_v1",
            admission=self.admission,
            confirmed_at=confirmed_at,
            offered_ids=offered_ids,
            before_ids=before_ids,
            retained_ids=sorted(alive),
            gated_out_illiquid=len(gated_out),
            admitted_liquid=len(admitted_ids),
            selective_new_ids=sorted(offered_set & after_selective),
            selective_rejected_ids=sorted(offered_set - after_selective),
            selective_evicted_ids=sorted(before_selective - after_selective),
        )
        return candidate

    def records(self):
        return [
            EpisodeCandidate(
                id=r[0],
                decision_at=r[1],
                available_at=r[2],
                maturity_at=r[3],
                key=r[4].tolist(),
                value=r[5].tolist(),
                label=r[6],
            )
            for _, r in sorted(self._store.items())
        ]

    def torch_snapshot(self, *, codec_id, context_id, cutoff, dtype, device):
        """Instantánea vectorizada en GPU/CPU para lectura top-k FP32 en `EpisodicReadout`."""
        import numpy as np
        import torch

        ordered = [self._store[rid] for rid in sorted(self._store)]
        count = len(ordered)
        if count == 0:
            keys = torch.empty((0, 64), dtype=torch.float32)
            values = torch.empty((0, 64), dtype=torch.float32)
            labels = torch.empty((0,), dtype=torch.float64)
            ids = torch.empty((0,), dtype=torch.int64)
            decision_at = torch.empty((0,), dtype=torch.int64)
            available_at = torch.empty((0,), dtype=torch.int64)
            maturity_at = torch.empty((0,), dtype=torch.int64)
        else:
            keys = torch.from_numpy(
                np.stack([r[4] for r in ordered]).astype(np.float32, copy=False)
            )
            values = torch.from_numpy(
                np.stack([r[5] for r in ordered]).astype(np.float32, copy=False)
            )
            labels = torch.tensor([r[6] for r in ordered], dtype=torch.float64)
            ids = torch.tensor([r[0] for r in ordered], dtype=torch.int64)
            decision_at = torch.tensor([r[1] for r in ordered], dtype=torch.int64)
            available_at = torch.tensor([r[2] for r in ordered], dtype=torch.int64)
            maturity_at = torch.tensor([r[3] for r in ordered], dtype=torch.int64)
        return TorchEpisodeSnapshot(
            keys=keys,
            values=values,
            labels=labels,
            ids=ids,
            decision_at=decision_at,
            available_at=available_at,
            maturity_at=maturity_at,
            cutoff=cutoff,
            codec_id=codec_id,
            context_id=context_id,
            dtype=dtype,
            device=device,
            max_capacity=max(self.config.capacity, TORCH_BANK_MAX_CAPACITY),
        )

    def snapshot(self):
        import numpy as np
        import torch

        ordered = [self._store[rid] for rid in sorted(self._store)]
        count = len(ordered)
        return dict(
            backend="torch_gpu_v1",
            admission=self.admission,
            codec_id=self._codec_id,
            scope=dict(self._scope),
            seen=self._seen,
            eligible_seen=self._eligible_seen,
            last_confirmed_at=self._last_confirmed_at,
            rng_state=json.loads(json.dumps(self._rng.bit_generator.state)),
            reservoir=list(self._reservoir),
            selective=dict(self._selective),
            recent=list(self._recent),
            ids=torch.tensor([r[0] for r in ordered], dtype=torch.int64),
            decision_at=torch.tensor([r[1] for r in ordered], dtype=torch.int64),
            available_at=torch.tensor([r[2] for r in ordered], dtype=torch.int64),
            maturity_at=torch.tensor([r[3] for r in ordered], dtype=torch.int64),
            keys=torch.from_numpy(np.stack([r[4] for r in ordered]))
            if count
            else torch.empty((0, 64), dtype=torch.float32),
            values=torch.from_numpy(np.stack([r[5] for r in ordered]))
            if count
            else torch.empty((0, 64), dtype=torch.float32),
            labels=torch.tensor([r[6] for r in ordered], dtype=torch.float64),
            receipt=self.receipt,
        )

    def restore(self, payload):
        if (
            not isinstance(payload, dict)
            or payload.get("backend") != "torch_gpu_v1"
            or payload.get("admission") != self.admission
            or payload.get("codec_id") != self._codec_id
            or payload.get("scope") != self._scope
        ):
            raise ValueError("El snapshot no corresponde a este TorchEpisodicBank")
        restored = TorchEpisodicBank(
            self.config,
            admission=self.admission,
            codec_id=self._codec_id,
            **self._scope,
        )
        restored._seen = int(payload["seen"])
        restored._eligible_seen = int(payload["eligible_seen"])
        restored._last_confirmed_at = int(payload["last_confirmed_at"])
        restored._rng.bit_generator.state = json.loads(json.dumps(payload["rng_state"]))
        restored._reservoir = [int(v) for v in payload["reservoir"]]
        restored._selective = {int(k): float(v) for k, v in payload["selective"].items()}
        restored._recent = [int(v) for v in payload["recent"]]
        ids = payload["ids"].tolist()
        dec = payload["decision_at"].tolist()
        avail = payload["available_at"].tolist()
        mat = payload["maturity_at"].tolist()
        keys = payload["keys"].numpy()
        vals = payload["values"].numpy()
        labels = payload["labels"].tolist()
        restored._store = {
            int(ids[i]): (
                int(ids[i]),
                int(dec[i]),
                int(avail[i]),
                int(mat[i]),
                keys[i].copy(),
                vals[i].copy(),
                float(labels[i]),
            )
            for i in range(len(ids))
        }
        restored._receipt = (
            None if payload["receipt"] is None else json.loads(_canonical(payload["receipt"]))
        )
        return restored

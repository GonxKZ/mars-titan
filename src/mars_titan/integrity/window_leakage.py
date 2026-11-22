"""Escáner de fugas sobre la matriz tabular real de cada ventana, solo en validación.

Recorre la validación de cada vista con el mismo lector y la misma matriz que la referencia
tabular (`tabular_corpus._matrix`), la guarda por columnas en un archivo temporal del destino
y la escanea con `leakage_scan.scan_blocks`. No ajusta nada ni lee calibración, evaluación
o el test reservado.

Con entradas con máscara, las columnas de un bloque ausente valen 0 en la matriz. Aquí se
tratan como ausentes, porque ese relleno empata a muchos activos de una sesión y diluiría una
fuga presente en las demás filas. Los bits de presencia se escanean como columnas, así que
una fuga que estuviera en la ausencia de un bloque también se vería.

Una ventana marcada se revisa por modalidad con `review_window`, que aporta evidencia para
decidir sobre la marca sin cambiar los umbrales ni el resultado del escaneo.
"""

import argparse
import json
import resource
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from mars_titan.data.price_windows import PRICE_WINDOW_CHANNELS
from mars_titan.data.storage import atomic_json, sha256
from mars_titan.integrity import leakage_scan
from mars_titan.models.baselines.inputs import MODALITIES
from mars_titan.training.corpus_inputs import CorpusDataset
from mars_titan.training.tabular_corpus import _matrix

KIND = "window_input_leakage_scan"
SUMMARY = "window_input_leakage_summary"
REVIEW = "window_input_leakage_review"
# Semilla de las permutaciones de la revisión, fijada al escribirla (14 de octubre de 2026).
REVIEW_SEED = 20261014
PARTITION = "validation"
CODE = (
    "integrity/window_leakage.py",
    "integrity/leakage_scan.py",
    "training/tabular_corpus.py",
    "training/corpus_inputs.py",
    "data/price_windows.py",
)


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def column_layout(batch, masked, *, technical_version=None):
    """Nombres de las columnas de la matriz y tramo de columnas de cada modalidad."""
    from mars_titan.data import technical_features

    names, spans = [], {}
    for name in MODALITIES:
        shape = batch["inputs"][name].shape[1:]
        start = len(names)
        if name == "prices" and len(shape) == 2 and shape[1] == len(PRICE_WINDOW_CHANNELS):
            names += [f"prices.{s}.{c}" for s in range(shape[0]) for c in PRICE_WINDOW_CHANNELS]
        else:
            names += [f"{name}.{i}" for i in range(int(np.prod(shape)))]
        spans[name] = (start, len(names))
    if masked:
        names += [f"presence.{name}" for name in MODALITIES]
    if technical_version is not None:
        if technical_version not in technical_features.VERSIONS:
            raise ValueError("La versión de rasgos técnicos del escáner no está declarada")
        start = len(names)
        names += [f"technical.{col}" for col in technical_features.VERSIONS[technical_version]]
        spans["technical"] = (start, len(names))
    return names, spans


def _technical_rows_for_dataset(dataset, version):
    """Calcular los rasgos técnicos de cada activo del corpus en la versión solicitada."""
    from mars_titan.data import technical_features

    by_asset = {}
    for asset in dataset.assets:
        prices, available = dataset.asset_prices(asset)
        days = available.astype("datetime64[us]").astype("datetime64[D]")
        kwargs = dict(version=version)
        if version == technical_features.NAME_V3 and getattr(dataset, "unadjusted_root", None):
            kwargs["unadjusted_close"] = dataset._unadjusted_close(asset, days)
        rows = technical_features.technical_features(
            prices, days, *dataset._market_factor(asset["market"]), **kwargs
        )
        by_asset[f"{asset['market']}/{asset['symbol']}"] = (available, rows)
    return by_asset


def _session_gaussian_ranks(frame, matrix, columns):
    """Rangos gaussianos por sesión (mercado, instante) sobre las columnas seleccionadas."""
    import torch

    from mars_titan.models.titans.session_ranks import gaussian_ranks

    result = np.full((len(frame), len(columns)), np.nan, dtype=np.float32)
    groups = frame.groupby(list(leakage_scan.KEYS), sort=False).indices
    for rows in groups.values():
        idx = np.asarray(rows, dtype=np.int64)
        values = np.asarray(matrix[idx][:, columns], dtype=np.float32)
        finite = np.isfinite(values)
        cleaned = np.where(finite, values, 0.0)
        ranked = gaussian_ranks(
            torch.from_numpy(cleaned),
            torch.from_numpy(finite),
        ).numpy()
        ranked[~finite] = np.nan
        result[idx] = ranked
    return result


def window_matrix(
    dataset,
    path,
    *,
    batch_size=1024,
    include_technical=None,
    include_session_ranks=False,
):
    """Escribir la validación de una vista en `path` por columnas y devolver claves y nombres.

    Por defecto conserva exactamente la matriz de las cinco modalidades. Con `include_technical`
    (`long_horizon_v1|v2|v3`) añade explícitamente todas las columnas `technical.<nombre>` y
    con `include_session_ranks=True` añade además los rangos gaussianos por sesión
    (`session_rank_inputs_v1`) de los rasgos técnicos y canales clave.
    """
    from mars_titan.data import technical_features

    if include_technical is not None and include_technical not in technical_features.VERSIONS:
        raise ValueError("La versión de rasgos técnicos del escáner no está declarada")
    if type(include_session_ranks) is not bool:
        raise ValueError("include_session_ranks debe ser un booleano explícito")
    count = dataset.manifest["counts"][PARTITION]
    masked = dataset.masked
    tech_lookup = (
        None
        if include_technical is None or dataset.technical == include_technical
        else _technical_rows_for_dataset(dataset, include_technical)
    )
    tech_width = (
        len(technical_features.VERSIONS[include_technical]) if include_technical is not None else 0
    )
    keys = dict(market=[], asset_id=[], prediction_at=[], target=[])
    matrix, names, spans, filled = None, None, None, 0
    rank_source_indices, rank_names = [], []
    for batch in dataset.batches(partition=PARTITION, batch_size=batch_size, epoch=0, seed=0):
        values = _matrix(batch, np.float32, presence=masked)
        size = len(values)
        if matrix is None:
            names, spans = column_layout(batch, masked, technical_version=include_technical)
            base_width = len(names) - tech_width
            _require(base_width == values.shape[1], "Los nombres no cubren la matriz tabular")
            if include_session_ranks:
                # Incluir rasgos técnicos (si existen) y el último paso de precios + fundamentales.
                if include_technical is not None:
                    t_start, t_stop = spans["technical"]
                    rank_source_indices.extend(range(t_start, t_stop))
                    rank_names.extend(
                        f"session_rank.{col}"
                        for col in technical_features.VERSIONS[include_technical]
                    )
                p_start, p_stop = spans["prices"]
                step_channels = batch["inputs"]["prices"].shape[2]
                last_step_start = p_stop - step_channels
                for c in range(min(5, step_channels)):
                    rank_source_indices.append(last_step_start + c)
                    rank_names.append(f"session_rank.{names[last_step_start + c]}")
                f_start, f_stop = spans["fundamentals"]
                f_width = f_stop - f_start
                f_values = f_width // 3 if f_width % 3 == 0 else f_width
                for c in range(f_values):
                    rank_source_indices.append(f_start + c)
                    rank_names.append(f"session_rank.{names[f_start + c]}")
                names = names + rank_names
            matrix = np.lib.format.open_memmap(
                path, mode="w+", dtype=np.float32, shape=(count, len(names)), fortran_order=True
            )
        _require(filled + size <= count, "La validación supera su recuento declarado")
        if masked:
            for index, name in enumerate(MODALITIES):
                start, stop = spans[name]
                values[~batch["presence"][:, index], start:stop] = np.nan
        base_cols = values.shape[1]
        matrix[filled : filled + size, :base_cols] = values
        if include_technical is not None:
            t_start, t_stop = spans["technical"]
            if tech_lookup is None:
                # El dataset ya anexó exactamente esta versión técnica al final de `charts`.
                tech_block = batch["inputs"]["charts"][:, -tech_width:]
            else:
                tech_block = np.empty((size, tech_width), dtype=np.float32)
                pred_us = batch["prediction_at"].astype("datetime64[us]").astype(np.int64)
                for row_idx, (sample_id, moment) in enumerate(
                    zip(batch["sample_ids"], pred_us, strict=True)
                ):
                    asset_key = "/".join(sample_id.split("/")[:2])
                    available, rows_tech = tech_lookup[asset_key]
                    pos = int(np.searchsorted(available, moment, side="right")) - 1
                    _require(pos >= 0, "Una fila de validación precede a los precios del activo")
                    tech_block[row_idx] = rows_tech[pos]
            matrix[filled : filled + size, t_start:t_stop] = tech_block
        keys["market"] += list(batch["market"])
        keys["asset_id"] += ["/".join(s.split("/")[:2]) for s in batch["sample_ids"]]
        keys["prediction_at"].append(batch["prediction_at"])
        keys["target"].append(batch["target"])
        filled += size
    _require(matrix is not None and filled == count, "La validación no tiene sus filas declaradas")
    frame = pd.DataFrame(
        dict(
            market=keys["market"],
            asset_id=keys["asset_id"],
            prediction_at=np.concatenate(keys["prediction_at"]),
            target=np.concatenate(keys["target"]),
        )
    )
    if include_session_ranks and rank_source_indices:
        rank_start = len(names) - len(rank_names)
        matrix[:, rank_start:] = _session_gaussian_ranks(frame, matrix, rank_source_indices)
    matrix.flush()
    return frame, matrix, names


def scan_window(
    manifest,
    destination,
    *,
    input_policy,
    lag,
    chunk=32,
    batch_size=1024,
    include_technical=None,
    include_session_ranks=False,
    market_factor_policy="declared_or_none",
    unadjusted_root=None,
):
    """Escanear la validación de una vista y publicar su informe en `destination`."""
    started, clock = time.perf_counter(), time.process_time()
    dataset_kwargs = dict(input_policy=input_policy)
    if market_factor_policy != "declared_or_none":
        dataset_kwargs["market_factor_policy"] = market_factor_policy
    if unadjusted_root is not None:
        dataset_kwargs["unadjusted_root"] = unadjusted_root
    dataset = CorpusDataset(Path(manifest), **dataset_kwargs)
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    scratch = destination.with_name(f".{destination.stem}.matrix.npy")
    scratch.unlink(missing_ok=True)
    try:
        keys, matrix, names = window_matrix(
            dataset,
            scratch,
            batch_size=batch_size,
            include_technical=include_technical,
            include_session_ranks=include_session_ranks,
        )
        _require(
            keys["prediction_at"].max() < np.datetime64("2024-01-01"),
            "La validación de la vista llega al test reservado",
        )
        blocks = (
            (names[start : start + chunk], matrix[:, start : start + chunk])
            for start in range(0, len(names), chunk)
        )
        result = leakage_scan.scan_blocks(keys, blocks, lag=lag, chunk=chunk)
    finally:
        scratch.unlink(missing_ok=True)
    root = Path(__file__).parents[1]
    code_files = list(CODE)
    if include_technical is not None:
        code_files.append("data/technical_features.py")
    if include_session_ranks:
        code_files.append("models/titans/session_ranks.py")
    report = dict(
        result,
        kind=KIND,
        partition=PARTITION,
        view_sha256=dataset.identity,
        input_policy=input_policy,
        features=len(names),
        checked_columns=sum(entry["sessions"] > 0 for entry in result["columns"]),
        absent_blocks="missing",
        first_prediction_at=str(keys["prediction_at"].min()),
        last_prediction_at=str(keys["prediction_at"].max()),
        code={name: sha256(root / name) for name in code_files},
        seconds=time.perf_counter() - started,
        cpu_seconds=time.process_time() - clock,
        max_rss_gib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2,
        final_test_opened=False,
    )
    if include_technical is not None:
        report["technical_version"] = include_technical
    if include_session_ranks:
        report["session_ranks_included"] = True
    atomic_json(destination, report)
    return report


def scan_technical_and_ranks(
    manifest,
    destination,
    *,
    input_policy,
    lag,
    version="long_horizon_v2",
    include_session_ranks=True,
    chunk=32,
    batch_size=1024,
    market_factor_policy="declared_or_none",
    unadjusted_root=None,
):
    """Atajo explícito para auditar los 46 rasgos técnicos y `session_rank_inputs_v1`."""
    return scan_window(
        manifest,
        destination,
        input_policy=input_policy,
        lag=lag,
        chunk=chunk,
        batch_size=batch_size,
        include_technical=version,
        include_session_ranks=include_session_ranks,
        market_factor_policy=market_factor_policy,
        unadjusted_root=unadjusted_root,
    )


def review_window(
    manifest,
    report_path,
    modality,
    destination,
    *,
    input_policy,
    permutations,
    seed=REVIEW_SEED,
    batch_size=1024,
):
    """Revisar las columnas marcadas de una modalidad en la validación de una vista.

    Solo cuentan para la regla las sesiones con al menos `min_assets` filas con la modalidad
    presente. La revisión reúne esas filas y describe cada sesión: activos y vectores distintos
    de la modalidad, porque muchos activos con el mismo vector reducen la muestra efectiva. Con
    `leakage_scan.permutation_null` repite la puntuación del escáner, que debe marcar las mismas
    columnas que el informe, y mide cuántas marcaría la regla por azar con esas mismas sesiones.
    No cambia ningún umbral ni el resultado del escaneo.
    """
    started, clock = time.perf_counter(), time.process_time()
    report_path = Path(report_path)
    report = json.loads(report_path.read_text())
    dataset = CorpusDataset(Path(manifest), input_policy=input_policy)
    _require(
        report.get("kind") == KIND and report.get("view_sha256") == dataset.identity,
        "El informe no es el escaneo de esta vista",
    )
    _require(dataset.masked and modality in MODALITIES, "La revisión necesita una modalidad")
    marked = [name for name in report["flagged"] if name.startswith(f"{modality}.")]
    _require(marked, f"El informe no marca ninguna columna de {modality}")
    index = MODALITIES.index(modality)
    keys = dict(market=[], asset_id=[], prediction_at=[], target=[])
    values, names = [], None
    for batch in dataset.batches(partition=PARTITION, batch_size=batch_size, epoch=0, seed=0):
        if names is None:
            names, spans = column_layout(batch, True)
            start, stop = spans[modality]
            names = names[start:stop]
        present = batch["presence"][:, index]
        if not present.any():
            continue
        values.append(_matrix(batch, np.float32, presence=True)[present, start:stop])
        keys["market"] += list(np.asarray(batch["market"])[present])
        keys["asset_id"] += [
            "/".join(s.split("/")[:2]) for s in np.asarray(batch["sample_ids"])[present]
        ]
        keys["prediction_at"].append(batch["prediction_at"][present])
        keys["target"].append(batch["target"][present])
    _require(values, f"Ninguna fila de validación tiene {modality}")
    frame = pd.DataFrame(
        dict(
            market=keys["market"],
            asset_id=keys["asset_id"],
            prediction_at=np.concatenate(keys["prediction_at"]),
            target=np.concatenate(keys["target"]),
        )
    )
    values = np.concatenate(values)
    thresholds = report["thresholds"]
    sizes = frame.groupby(list(leakage_scan.KEYS))["target"].transform("size").to_numpy()
    kept = sizes >= thresholds["min_assets"]
    _require(kept.any(), f"Ninguna sesión tiene {thresholds['min_assets']} filas con {modality}")
    frame, values = frame[kept].reset_index(drop=True), values[kept]
    result = leakage_scan.permutation_null(
        frame, values, names, permutations=permutations, seed=seed, **thresholds
    )
    _require(
        result["observed"]["flagged"] == marked,
        "La revisión no reproduce las columnas que marca el informe",
    )
    scanned = {entry["column"]: entry["mean_abs_ic"] for entry in report["columns"]}
    differences = [
        abs(entry["mean_abs_ic"] - scanned[entry["column"]])
        for entry in result["observed"]["columns"]
        if entry["mean_abs_ic"] is not None
    ]
    sessions = [
        dict(
            market=market,
            prediction_at=str(moment),
            assets=len(rows),
            distinct_vectors=len(np.unique(values[rows], axis=0)),
        )
        for (market, moment), rows in frame.groupby(list(leakage_scan.KEYS)).indices.items()
    ]
    root = Path(__file__).parents[1]
    review = dict(
        schema_version=1,
        kind=REVIEW,
        created_at_utc=datetime.now(UTC).isoformat(),
        partition=PARTITION,
        modality=modality,
        view_sha256=dataset.identity,
        report_sha256=sha256(report_path),
        input_policy=input_policy,
        session_detail=sessions,
        max_difference_from_report=max(differences),
        **result,
        code={name: sha256(root / name) for name in CODE},
        seconds=time.perf_counter() - started,
        cpu_seconds=time.process_time() - clock,
        max_rss_gib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2,
        final_test_opened=False,
    )
    Path(destination).parent.mkdir(parents=True, exist_ok=True)
    atomic_json(destination, review)
    return review


def _strongest(report, count=5):
    defined = [entry for entry in report["columns"] if entry["mean_abs_ic"] is not None]
    defined.sort(key=lambda entry: entry["mean_abs_ic"], reverse=True)
    return [
        {key: entry[key] for key in ("column", "mean_abs_ic", "max_abs_ic", "past_mean_abs_ic")}
        for entry in defined[:count]
    ]


def scan_scope(campaign_path, scope, views, output, *, lag, windows=None, chunk=32):
    """Escanear las ventanas de un ámbito, reanudando las que ya tienen informe de su vista."""
    from mars_titan.training.masked_campaign import load_campaign, scope_views

    campaign = load_campaign(campaign_path)
    checked = scope_views(views, scope, campaign)
    selected = list(checked["windows"]) if windows is None else list(windows)
    _require(
        selected and set(selected) <= set(checked["windows"]),
        "Las ventanas escaneadas deben ser del ámbito",
    )
    folder = Path(output) / scope
    folder.mkdir(parents=True, exist_ok=True)
    rows = {}
    for window in selected:
        record = checked["windows"][window]
        destination = folder / f"{window}.json"
        report = json.loads(destination.read_text()) if destination.exists() else None
        if report is None or report.get("view_sha256") != record["sha256"]:
            report = scan_window(
                record["path"],
                destination,
                input_policy=campaign["input_policy"],
                lag=lag,
                chunk=chunk,
            )
        _require(report["placebo_lag"] == lag, f"{window} se escaneó con otro retardo")
        rows[window] = dict(
            view_sha256=report["view_sha256"],
            report_sha256=sha256(destination),
            rows=report["rows"],
            sessions=report["sessions"],
            features=report["features"],
            checked_columns=report["checked_columns"],
            flagged=report["flagged"],
            strongest=_strongest(report),
            seconds=report["seconds"],
        )
    summary = dict(
        schema_version=1,
        kind=SUMMARY,
        created_at_utc=datetime.now(UTC).isoformat(),
        campaign_sha256=sha256(Path(campaign_path)),
        scope=scope,
        views_report_sha256=checked["report_sha256"],
        partition=PARTITION,
        placebo_lag=lag,
        complete=set(rows) == set(checked["windows"]),
        windows=rows,
        flagged={window: row["flagged"] for window, row in rows.items() if row["flagged"]},
        unchecked=[window for window, row in rows.items() if not row["checked_columns"]],
        final_test_opened=False,
    )
    # Una ventana sin ninguna sesión con correlación definida no ha comprobado nada.
    summary["passed"] = summary["complete"] and not summary["flagged"] and not summary["unchecked"]
    atomic_json(folder / "summary.json", summary)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--campaign", type=Path, required=True)
    parser.add_argument("--scope", required=True)
    parser.add_argument("--views", type=Path, required=True, help="Carpeta de vistas del ámbito")
    parser.add_argument("--lag", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--window", action="append", help="Por defecto, todas las del ámbito")
    parser.add_argument("--review", help="Ventana escaneada cuya marca se revisa")
    parser.add_argument("--modality", choices=MODALITIES, help="Modalidad que se revisa")
    parser.add_argument(
        "--technical",
        choices=("long_horizon_v1", "long_horizon_v2", "long_horizon_v3"),
        default=None,
        help="Auditar también los rasgos técnicos de esa versión",
    )
    parser.add_argument(
        "--session-ranks",
        action="store_true",
        help="Auditar también los rangos gaussianos por sesión (session_rank_inputs_v1)",
    )
    parser.add_argument("--permutations", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=REVIEW_SEED)
    args = parser.parse_args(argv)
    if args.review is not None:
        from mars_titan.training.masked_campaign import load_campaign, scope_views

        _require(args.modality is not None, "La revisión necesita --modality")
        campaign = load_campaign(args.campaign)
        record = scope_views(args.views, args.scope, campaign)["windows"][args.review]
        folder = Path(args.output) / args.scope
        review = review_window(
            record["path"],
            folder / f"{args.review}.json",
            args.modality,
            folder / f"{args.review}.review-{args.modality}.json",
            input_policy=campaign["input_policy"],
            permutations=args.permutations,
            seed=args.seed,
        )
        print(
            json.dumps(
                dict(
                    observed=len(review["observed"]["flagged"]),
                    null=review["null"]["flagged_quantiles"],
                )
            )
        )
        return 0
    if args.technical is not None or args.session_ranks:
        from mars_titan.training.masked_campaign import load_campaign, scope_views

        campaign = load_campaign(args.campaign)
        checked = scope_views(args.views, args.scope, campaign)
        selected = list(checked["windows"]) if args.window is None else list(args.window)
        folder = Path(args.output) / args.scope
        folder.mkdir(parents=True, exist_ok=True)
        flagged = {}
        for window in selected:
            record = checked["windows"][window]
            report = scan_window(
                record["path"],
                folder / f"{window}.json",
                input_policy=campaign["input_policy"],
                lag=args.lag,
                include_technical=args.technical,
                include_session_ranks=args.session_ranks,
            )
            if report["flagged"]:
                flagged[window] = report["flagged"]
        passed = not flagged
        print(json.dumps(dict(scope=args.scope, flagged=flagged, passed=passed)))
        return 0 if passed else 1
    summary = scan_scope(
        args.campaign, args.scope, args.views, args.output, lag=args.lag, windows=args.window
    )
    print(json.dumps({key: summary[key] for key in ("scope", "complete", "flagged", "passed")}))
    return 0 if summary["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

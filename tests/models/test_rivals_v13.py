"""Rivales V13: una misma receta para todos, reanudación, archivo canónico y ventanas causales.

Cada prueba usa almacenes diminutos escritos con `SessionStoreWriter` y se ejecuta en CPU.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from mars_titan.data.dataset_v13 import load_v13_splits
from mars_titan.data.session_store_v13 import SessionStoreWriter
from mars_titan.models.rivals_v13 import common
from mars_titan.models.rivals_v13.data import (
    CausalWindowBuilder,
    RobustScaler,
    SessionFeatureSource,
    Timeline,
    epoch_order,
)
from mars_titan.models.rivals_v13.engine import (
    DEFAULT_TOOLS_DIR,
    DEFAULT_WEIGHTS_DIR,
    STATUS_DONE,
    STATUS_PAUSED,
    EarlyStopper,
    RunConfig,
    fit_val_scale,
    run_rival,
)
from mars_titan.models.rivals_v13.registry import SPECS, get_spec
from mars_titan.training.learning_hold import LearningHoldError

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = REPO_ROOT / "scripts"
if str(SCRIPTS) not in sys.path:  # el archivo canónico lo escribe una función de scripts/
    sys.path.insert(0, str(SCRIPTS))

TOOLS = Path(DEFAULT_TOOLS_DIR)
WEIGHTS = Path(DEFAULT_WEIGHTS_DIR)
MASTER_TOOLS = TOOLS / "MASTER" / "master.py"
MASTER_REASON = (
    f"Falta el código oficial de MASTER en {MASTER_TOOLS.parent}. Se obtiene con "
    "git clone --depth 1 https://github.com/SJTU-DMTai/MASTER"
)
BOOSTING_REASON = (
    f"Faltan LightGBM y XGBoost en {TOOLS / 'boosting' / 'venv'}. Se instalan aparte con "
    "python3.12 -m venv y pip install --only-binary :all: --no-deps lightgbm xgboost"
)
KRONOS_REASON = (
    f"Faltan el código oficial de Kronos en {TOOLS / 'Kronos'} (con su venv), o sus pesos "
    f"oficiales Kronos-mini y Kronos-Tokenizer-2k en {WEIGHTS}"
)
N_UNIVERSE = 20
N_ASSETS = 14
N_MODERN = 508  # 15 de train tras la purga, 119 de val, 119 de cal y 252 de eval
FIRST_DAY = 12_000
CANONICAL_KEYS = (
    *(f"cal_{k}" for k in ("pred", "y", "q", "vol", "adv", "exp", "aid", "day", "bounds", "conf")),
    *(f"ev_{k}" for k in ("pred", "y", "q", "vol", "adv", "exp", "aid", "day", "bounds", "conf")),
)
CORE_RIVALS = (
    "zero",
    "ridge",
    "boosting",
    "dlinear",
    "lstm",
    "gru",
    "transformer",
    "master",
    "itransformer",
    "patchtst",
    "timemixer",
    "mambastock",
    "master_official",
)
EXTRA_RIVALS = ("lightgbm", "xgboost", "kronos_zeroshot", "kronos_finetune")
ONE_SHOT = ("zero", "ridge", "kronos_zeroshot")
KRONOS_OPTIONS = dict(
    kronos_model="mini",
    kronos_lookback=8,
    kronos_predict_window=2,
    kronos_sample_count=1,
    kronos_iters_per_epoch=2,
    kronos_batch_size=4,
)
RIVAL_OPTIONS = dict(
    boosting=dict(trees_per_stage=5, min_samples_leaf=5),
    lightgbm=dict(
        trees_per_stage=5, lambda_l1=0.0, lambda_l2=1.0, num_leaves=7, min_data_in_leaf=5
    ),
    xgboost=dict(trees_per_stage=5, min_child_weight=1),
    kronos_zeroshot=KRONOS_OPTIONS,
    kronos_finetune=KRONOS_OPTIONS,
)


def _session(seed: int, day: int, *, century: bool = False) -> dict[str, torch.Tensor]:
    """Sesión determinada solo por `(seed, day)`; la etiqueta depende de la primera columna."""
    rng = np.random.default_rng([seed, day])
    n = N_ASSETS
    ids = np.sort(rng.choice(N_UNIVERSE, size=n, replace=False)).astype(np.int64)
    prices = rng.standard_normal((n, 24)).astype(np.float32)
    y6 = np.zeros((n, 6), dtype=np.float32)
    y6[:, 0] = 0.01 * prices[:, 0] + 0.003 * rng.standard_normal(n).astype(np.float32)
    mask6 = np.zeros((n, 6), dtype=np.float32)
    mask6[:, 0] = 1.0
    macro = np.repeat(rng.standard_normal((1, 18)).astype(np.float32), n, axis=0)

    def block(width: int) -> torch.Tensor:
        return torch.from_numpy(rng.standard_normal((n, width)).astype(np.float32))

    session = {
        "day_int": torch.tensor(day, dtype=torch.int64),
        "asset_ids": torch.from_numpy(ids),
        "prices": torch.from_numpy(prices),
        "fundamentals": block(19),
        "macro": torch.from_numpy(macro),
        "news": block(8),
        "charts": block(16),
        "physics_v4": block(4),
        "high_snr_context": torch.from_numpy(macro[:, :8].copy()),
        "exposures": block(4),
        "rmt_loadings": block(5),
        "modality_mask": torch.ones((n, 5), dtype=torch.bool),
        "modality_age": torch.ones((n, 5), dtype=torch.float32),
        "realized_vol": torch.full((n,), 0.02),
        "adv_usd": torch.full((n,), 1e7),
        "target_returns": torch.from_numpy(y6),
        "horizon_mask": torch.from_numpy(mask6),
    }
    if not century:
        session["target_valid_mask"] = torch.ones(n, dtype=torch.bool)
    return session


def write_store(
    root: Path, *, seed: int = 7, change_after: int | None = None, nan_vol_at: int | None = None
) -> Path:
    """Almacén CN diminuto; desde el índice `change_after + 1` las sesiones son otras."""
    dims = dict(
        prices_dim=24,
        fundamentals_dim=19,
        macro_dim=18,
        news_dim=8,
        charts_dim=16,
        physics_dim=4,
        context_dim=8,
        exposures_dim=4,
        rmt_dim=5,
    )
    tickers = [f"T{k:04d}" for k in range(N_UNIVERSE)]
    modern = SessionStoreWriter(
        root / "store" / "CN" / "modern",
        meta={"market": "CN", "splits_meta": {"dims": dims, "tickers": tickers}},
    )
    for k in range(N_MODERN):
        changed = change_after is not None and k > change_after
        session = _session(seed + (1000 if changed else 0), FIRST_DAY + k)
        if k == nan_vol_at:
            session["realized_vol"][0] = float("nan")
        modern.append(session)
    modern.close()
    century = SessionStoreWriter(root / "store" / "CN" / "century", meta={"market": "CN"})
    for k in range(10):
        century.append(_session(seed, 9_000 + k, century=True))
    century.close()
    return root


@pytest.fixture(scope="module")
def data_root(tmp_path_factory) -> Path:
    return write_store(tmp_path_factory.mktemp("rivals_v13_data"))


def write_candles(root: Path, *, first_day: int, last_day: int, seed: int = 5) -> Path:
    """Velas diarias sintéticas por ticker, con el formato de los precios preparados."""
    import pandas as pd

    days = np.arange(first_day, last_day + 1)
    sessions = [str(np.datetime64("1970-01-01") + np.timedelta64(int(d), "D")) for d in days]
    for k in range(N_UNIVERSE):
        rng = np.random.default_rng([seed, k])
        close = 10.0 * np.exp(np.cumsum(0.02 * rng.standard_normal(days.size)))
        open_ = close * np.exp(0.005 * rng.standard_normal(days.size))
        frame = pd.DataFrame(
            dict(
                open=open_,
                high=np.maximum(open_, close) * (1.0 + 0.004 * rng.random(days.size)),
                low=np.minimum(open_, close) * (1.0 - 0.004 * rng.random(days.size)),
                close=close,
                volume=1e6 * np.exp(0.3 * rng.standard_normal(days.size)),
                session=sessions,
            )
        )
        folder = root / "CN" / f"T{k:04d}"
        folder.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(folder / "prices.parquet")
    return root


@pytest.fixture(scope="module")
def candles_root(tmp_path_factory) -> Path:
    return write_candles(
        tmp_path_factory.mktemp("rivals_v13_candles"),
        first_day=FIRST_DAY - 30,
        last_day=FIRST_DAY + N_MODERN - 1,
    )


@pytest.fixture(scope="module")
def expected(data_root) -> dict[str, dict[str, np.ndarray]]:
    """Filas de cal y eval tal como están en el almacén, que todo archivo debe reproducir."""
    splits = load_v13_splits("CN", "v13_moderno_2000", data_root)
    out: dict[str, dict[str, np.ndarray]] = {}
    for name, prefix in (("cal", "cal"), ("eval", "ev")):
        sessions = list(splits[name])
        sizes = [int(s["asset_ids"].shape[0]) for s in sessions]
        edges = np.concatenate(([0], np.cumsum(sizes)))
        out[prefix] = dict(
            aid=np.concatenate([s["asset_ids"].numpy() for s in sessions]),
            day=np.concatenate(
                [np.full(n, int(s["day_int"])) for s, n in zip(sessions, sizes, strict=True)]
            ),
            y=np.concatenate([s["target_returns"][:, 0].numpy() for s in sessions]),
            bounds=np.stack([edges[:-1], edges[1:]], axis=1),
        )
    return out


class JumpClock:
    """Reloj que salta muy lejos tras unas lecturas: agota --max-hours en un punto fijo."""

    def __init__(self, jump_after: int) -> None:
        self.calls = 0
        self.jump_after = jump_after

    def __call__(self) -> float:
        self.calls += 1
        return 0.0 if self.calls <= self.jump_after else 1e9


def _config(rival: str, data_root: Path, out_root: Path, **changes) -> RunConfig:
    base = dict(
        rival=rival,
        market="CN",
        dataset_arm="v13_moderno_2000",
        data_root=str(data_root),
        out_root=str(out_root),
        seed=3,
        min_epochs=2,
        patience=1,
        max_epochs=3,
        d_model=16,
        lookback=3,
        shuffle_block=4,
        threads=1,
        ckpt_every_min=1e9,
        options=dict(RIVAL_OPTIONS.get(rival, {})),
    )
    base.update(changes)
    return RunConfig(**base)


def _needs(rival: str) -> None:
    if rival == "master_official" and not MASTER_TOOLS.is_file():
        pytest.skip(MASTER_REASON)
    if rival in ("lightgbm", "xgboost") and not (TOOLS / "boosting" / "venv").is_dir():
        pytest.skip(BOOSTING_REASON)
    if rival.startswith("kronos"):
        needed = [
            TOOLS / "Kronos" / "model" / "kronos.py",
            TOOLS / "Kronos" / "venv",
            WEIGHTS / "Kronos-mini" / "model.safetensors",
            WEIGHTS / "Kronos-Tokenizer-2k" / "model.safetensors",
        ]
        if not all(path.exists() for path in needed):
            pytest.skip(KRONOS_REASON)


def _launcher():
    spec = importlib.util.spec_from_file_location(
        "run_rivals_v13_fp32", SCRIPTS / "run_rivals_v13_fp32.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _load_npz(path: str) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


# ---------------------------------------------------------------------------
# Lanzador común: entrenar, cortar, reanudar y dejar el archivo canónico
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("rival", [*CORE_RIVALS, *EXTRA_RIVALS])
def test_rival_pauses_resumes_and_writes_the_canonical_archive(
    rival, data_root, candles_root, expected, tmp_path
):
    _needs(rival)
    spec = get_spec(rival)
    extra = {}
    if rival.startswith("kronos"):
        extra["options"] = dict(KRONOS_OPTIONS, ohlcv_root=str(candles_root))
    cut = run_rival(
        _config(rival, data_root, tmp_path, max_hours=1.0, **extra),
        clock=JumpClock(jump_after=6),
    )
    assert cut["status"] == STATUS_PAUSED and cut["stop_reason"] == "max_hours"
    run_dir = Path(cut["run_dir"])
    assert not (tmp_path / "npz").exists()  # un corte nunca deja un archivo a medias
    saved = sorted(p.name for p in (run_dir / "checkpoints").glob("*.pt"))
    assert saved, "el corte no guardó estado"
    assert not list(run_dir.rglob("*.tmp.*"))

    done = run_rival(_config(rival, data_root, tmp_path, **extra))
    assert done["status"] == STATUS_DONE and done["rival"] == spec.rival_id
    assert done["origin"] == spec.origin and done["precision"] == "fp32_strict"
    assert done["device"] == "cpu"
    flags = done["fp32_strict"]
    assert flags["allow_tf32_matmul"] is False and flags["allow_tf32_cudnn"] is False
    assert flags["float32_matmul_precision"] == "highest"

    kinds = [rec["kind"] for rec in common.read_jsonl(run_dir / "telemetry.jsonl")]
    assert kinds[0] == "start" and kinds[-1] == "done"
    assert kinds.index("paused") < kinds.index("resume")
    epochs = [r for r in common.read_jsonl(run_dir / "telemetry.jsonl") if r["kind"] == "epoch"]
    if rival in ONE_SHOT:
        assert done["epochs"] == 0 and done["stop_reason"] == "one_shot_fit"
    else:
        assert done["stop_reason"] in ("patience_on_val_ic", "max_epochs_safety")
        assert [r["epoch"] for r in epochs] == list(range(1, done["epochs"] + 1))
        assert 2 <= done["epochs"] <= 3 and 1 <= done["best_epoch"] <= done["epochs"]
        for record in epochs:
            for key in ("train_loss", "val_ic", "epoch_seconds", "rss_gb", "peak_rss_gb"):
                assert np.isfinite(record[key]), key
        # El mejor es la época guardada; una posterior solo lo releva si mejora más que min_delta.
        assert epochs[done["best_epoch"] - 1]["val_ic"] == pytest.approx(done["best_val_ic"])
        assert max(r["val_ic"] for r in epochs) <= done["best_val_ic"] + 5e-4
        assert {"last.pt", "best.pt"} <= {p.name for p in (run_dir / "checkpoints").glob("*")}

    archive = _load_npz(done["npz"]["path"])
    assert set(CANONICAL_KEYS) <= set(archive)
    assert str(archive["champion_id"]) == spec.rival_id and str(archive["market"]) == "CN"
    assert str(archive["precision"]) == "fp32_strict"
    for prefix, n_sessions in (("cal", 114), ("ev", 252)):
        want = expected[prefix]
        assert archive[f"{prefix}_bounds"].shape == (n_sessions, 2)
        np.testing.assert_array_equal(archive[f"{prefix}_bounds"], want["bounds"])
        np.testing.assert_array_equal(archive[f"{prefix}_aid"], want["aid"])
        np.testing.assert_array_equal(archive[f"{prefix}_day"], want["day"])
        np.testing.assert_array_equal(archive[f"{prefix}_y"], want["y"])
        rows = want["aid"].shape[0]
        assert archive[f"{prefix}_pred"].shape == (rows,)
        assert archive[f"{prefix}_q"].shape == (rows, 9)
        for key in ("pred", "y", "q", "vol", "adv", "exp", "conf"):
            values = archive[f"{prefix}_{key}"]
            assert values.dtype == np.float32 and np.isfinite(values).all(), key
        assert int(archive[f"{prefix}_day"].max()) < common.PRE_2024_EPOCH_DAY
    assert done["audit_loader"] == dict(
        ok=True, sessions=252, rows=int(expected["ev"]["aid"].shape[0]), max_day=12_507, nan_count=0
    )
    if rival == "zero":
        assert not archive["ev_pred"].any()
    else:
        assert np.isfinite(done["eval"]["ic"]) and float(archive["ev_pred"].std()) > 0.0
    if rival in ("ridge", "boosting", "lightgbm", "xgboost"):
        assert done["eval"]["ic"] > 0.3  # la señal sintética es lineal y fuerte
    if rival.startswith("kronos"):
        used = done["hyperparameters"]
        assert done["selected_head"] in ("oc_ret", "cc_ret", "cc_z")
        assert used["pretrain_data_end"] == "2024-06" and "2024" in used["pretrain_note"]
        assert used["ohlcv_last_day"] < common.PRE_2024_EPOCH_DAY
        assert done["eval"]["rows_without_prediction"] == 0  # todas tienen 8 velas previas

    again = run_rival(_config(rival, data_root, tmp_path, **extra))
    assert again["already_done"] is True and again["npz"] == done["npz"]


@pytest.mark.parametrize(
    "rival", ["gru", "master_official", "ridge", "boosting", "lightgbm", "xgboost"]
)
def test_a_resumed_run_gives_the_predictions_of_an_uninterrupted_one(rival, data_root, tmp_path):
    _needs(rival)
    whole = run_rival(_config(rival, data_root, tmp_path / "whole"))
    cut = run_rival(
        _config(rival, data_root, tmp_path / "cut", max_hours=1.0), clock=JumpClock(jump_after=6)
    )
    assert cut["status"] == STATUS_PAUSED
    resumed = run_rival(_config(rival, data_root, tmp_path / "cut"))
    assert resumed["epochs"] == whole["epochs"] and resumed["best_epoch"] == whole["best_epoch"]
    a, b = _load_npz(whole["npz"]["path"]), _load_npz(resumed["npz"]["path"])
    for key in ("cal_pred", "ev_pred", "ev_q"):
        np.testing.assert_allclose(a[key], b[key], rtol=1e-5, atol=1e-7, err_msg=key)


def test_training_raises_the_validation_ic_of_a_learnable_signal(data_root, tmp_path):
    receipt = run_rival(
        _config(
            "transformer",
            data_root,
            tmp_path,
            lr=3e-3,
            min_epochs=8,
            patience=8,
            max_epochs=8,
            options=dict(warmup_steps=0),
        )
    )
    records = common.read_jsonl(Path(receipt["run_dir"]) / "telemetry.jsonl")
    epochs = [r for r in records if r["kind"] == "epoch"]
    assert len(epochs) == 8 and epochs[-1]["train_loss"] < epochs[0]["train_loss"]
    assert receipt["best_val_ic"] > epochs[0]["val_ic"] and receipt["best_val_ic"] > 0.2
    assert receipt["eval"]["ic"] > 0.15  # informativa: no interviene en ninguna selección


def test_a_run_folder_refuses_another_configuration(data_root, tmp_path):
    run_rival(_config("zero", data_root, tmp_path))
    with pytest.raises(RuntimeError, match="another configuration"):
        run_rival(_config("zero", data_root, tmp_path, lookback=5))
    other = run_rival(_config("zero", data_root, tmp_path, lookback=5, tag="lb5"))
    assert other["status"] == STATUS_DONE and other["run_dir"].endswith("Zero__s3__lb5")


def test_values_the_archive_cannot_store_stop_the_run_before_any_training(tmp_path):
    root = write_store(tmp_path / "data", nan_vol_at=N_MODERN - 3)  # una sesión de eval
    with pytest.raises(RuntimeError, match="non-finite vol"):
        run_rival(_config("gru", root, tmp_path / "out"))
    assert not list((tmp_path / "out").rglob("*.pt")) and not (tmp_path / "out" / "npz").exists()
    (error,) = common.read_jsonl(next((tmp_path / "out").rglob("telemetry.jsonl")))
    assert error["kind"] == "error" and error["type"] == "RuntimeError" and error["rival"] == "GRU"


def test_the_continuous_arm_trains_on_the_historical_sessions_too(data_root, tmp_path):
    receipt = run_rival(
        _config("ridge", data_root, tmp_path, dataset_arm="v13_continuo_1926"),
    )
    assert receipt["data"]["train"]["sessions"] == 20 and receipt["data"]["century_sessions"] == 10
    assert receipt["data"]["train"]["first_day"] == 9_000
    assert receipt["fit"]["train_rows"] == 20 * N_ASSETS


def test_ridge_matches_the_in_memory_baseline_it_replaces(data_root, tmp_path):
    from mars_titan.models.baselines.master_cross_stock_sota import RidgeCrossSectionBaseline
    from mars_titan.models.rivals_v13.data import extract_features
    from mars_titan.models.rivals_v13.tabular import tabular_rows

    receipt = run_rival(_config("ridge", data_root, tmp_path))
    splits = load_v13_splits("CN", "v13_moderno_2000", data_root)

    def flat(name):
        feats = [extract_features(s, i) for i, s in enumerate(splits[name])]
        sizes = np.cumsum([0] + [f.n_assets for f in feats])
        bounds = list(zip(sizes[:-1].tolist(), sizes[1:].tolist(), strict=True))
        x = np.concatenate([tabular_rows(f) for f in feats])
        return x, np.concatenate([f.y for f in feats]), bounds

    x_tr, y_tr, b_tr = flat("train")
    x_va, y_va, b_va = flat("val")
    x_ev, _, _ = flat("eval")
    reference = RidgeCrossSectionBaseline()
    info = reference.fit(x_tr, y_tr, b_tr, x_va, y_va, b_va)
    assert receipt["fit"]["selected_alpha"] == info["selected_hp"]["alpha"]
    ours = _load_npz(receipt["npz"]["path"])["ev_pred"].astype(np.float64)
    theirs = reference.predict(x_ev).astype(np.float64)
    # Mismos pesos: las dos predicciones solo difieren en la escala de unidades.
    ratio = float(np.dot(ours, theirs) / np.dot(theirs, theirs))
    np.testing.assert_allclose(ours, ratio * theirs, rtol=2e-3, atol=2e-6)


# ---------------------------------------------------------------------------
# Ventanas causales (MASTER): nada posterior a la sesión entra en su ventana
# ---------------------------------------------------------------------------


def _source(root: Path, *, scaled: bool) -> tuple[Timeline, SessionFeatureSource]:
    timeline = Timeline(load_v13_splits("CN", "v13_moderno_2000", root))
    scaler = RobustScaler.fit(timeline, seed=0) if scaled else None
    return timeline, SessionFeatureSource(timeline, cache_sessions=16, scaler=scaler)


def test_window_aligns_past_sessions_by_asset_and_masks_the_absent(data_root):
    timeline, source = _source(data_root, scaled=False)
    builder = CausalWindowBuilder(source, lookback=4)
    index = 40
    window = builder.window(index)
    current = source.get(index)
    width = source.feature_dim
    assert window.x.shape == (N_ASSETS, 4, width + 1) and window.ctx.shape == (4, 26)
    np.testing.assert_array_equal(window.x[:, 3, :width], current.x)
    assert window.present[:, 3].all()
    for back in (1, 2, 3):
        past = source.get(index - back)
        row_of = {int(a): r for r, a in enumerate(past.ids)}
        np.testing.assert_array_equal(window.ctx[3 - back], past.ctx)
        for row, asset in enumerate(current.ids.tolist()):
            cell = window.x[row, 3 - back]
            if asset in row_of:
                np.testing.assert_array_equal(cell[:width], past.x[row_of[asset]])
                assert cell[width] == 1.0 and window.present[row, 3 - back]
            else:  # no cotizó ese día: ceros y máscara 0, nunca un relleno
                assert not cell.any() and not window.present[row, 3 - back]
    assert not window.present.all(), "el almacén de prueba debe tener ausencias"
    first = builder.window(0)
    assert not first.present[:, :3].any() and not first.x[:, :3].any()


def test_device_windows_equal_the_numpy_reference_bit_for_bit(data_root):
    timeline, source = _source(data_root, scaled=True)
    builder = CausalWindowBuilder(source, lookback=5)
    val_lo = timeline.bounds("val")[0]
    for index in (0, 1, 3, val_lo - 1, val_lo, val_lo + 1, len(timeline) - 1):
        reference = builder.window(index)
        tensors = builder.window_tensors(index)
        assert tensors["x"].dtype == torch.float32 and tensors["x"].shape[0] == 5
        np.testing.assert_array_equal(tensors["x"].transpose(0, 1).numpy(), reference.x)
        np.testing.assert_array_equal(tensors["ctx"].numpy(), reference.ctx)
        np.testing.assert_array_equal(tensors["x"][..., -1].T.numpy() > 0.5, reference.present)


def test_master_windows_and_predictions_ignore_every_future_session(data_root, tmp_path):
    if not MASTER_TOOLS.is_file():
        pytest.skip(MASTER_REASON)
    from mars_titan.models.rivals_v13.master_official import load_official_master

    timeline, source = _source(data_root, scaled=True)
    store_cut = 40  # el otro almacén cambia todas las sesiones posteriores a este índice
    other_root = write_store(tmp_path / "future_changed", change_after=store_cut)
    cut = int(np.searchsorted(timeline.days, FIRST_DAY + store_cut))  # última sesión común
    assert int(timeline.days[cut]) == FIRST_DAY + store_cut and timeline.split_of(cut) == "val"
    other_timeline, other_source = _source(other_root, scaled=True)
    # El escalado se ajusta solo con train: no cambia aunque cambien val, cal y eval.
    for name in ("x_center", "x_scale", "ctx_center", "ctx_scale"):
        np.testing.assert_array_equal(
            getattr(source.scaler, name), getattr(other_source.scaler, name)
        )

    lookback = 5
    builder = CausalWindowBuilder(source, lookback)
    other = CausalWindowBuilder(other_source, lookback)
    official, _ = load_official_master(DEFAULT_TOOLS_DIR)
    torch.manual_seed(0)
    d_feat, d_market = builder.input_dim, builder.context_dim
    model = official.MASTER(
        d_feat=d_feat,
        d_model=16,
        t_nhead=4,
        s_nhead=2,
        T_dropout_rate=0.5,
        S_dropout_rate=0.5,
        gate_input_start_index=d_feat,
        gate_input_end_index=d_feat + d_market,
        beta=2.0,
    ).eval()

    def predict(window) -> np.ndarray:
        x = torch.from_numpy(window.x)
        market = torch.from_numpy(window.ctx).unsqueeze(0).expand(x.shape[0], -1, -1)
        with torch.no_grad():
            return model(torch.cat([x, market], dim=-1)).numpy()

    for index in range(cut - 12, cut + 1):  # hasta la última sesión común, incluida
        a, b = builder.window(index), other.window(index)
        np.testing.assert_array_equal(a.x, b.x)
        np.testing.assert_array_equal(a.present, b.present)
        np.testing.assert_array_equal(a.ctx, b.ctx)
        np.testing.assert_array_equal(predict(a), predict(b))
    # Control: la perturbación existe y sí llega a las ventanas posteriores.
    after_a, after_b = builder.window(cut + 1), other.window(cut + 1)
    assert not np.array_equal(after_a.features.ids, after_b.features.ids) or not np.array_equal(
        after_a.x, after_b.x
    )
    # La ventana posterior conserva intacto su pasado común.
    shared = builder.window(cut + 2).ctx[: lookback - 2], other.window(cut + 2).ctx[: lookback - 2]
    np.testing.assert_array_equal(*shared)


# ---------------------------------------------------------------------------
# Velas de Kronos: solo antes de 2024 y solo el pasado de cada sesión
# ---------------------------------------------------------------------------


def test_candles_from_2024_on_are_never_loaded(tmp_path):
    from mars_titan.models.rivals_v13.kronos import OhlcvPanel, epoch_day_of

    seal = common.PRE_2024_EPOCH_DAY
    root = write_candles(tmp_path, first_day=seal - 20, last_day=seal + 9)  # diez días de 2024
    panel = OhlcvPanel.load(root, "CN", [f"T{k:04d}" for k in range(N_UNIVERSE)])
    assert len(panel.days) == N_UNIVERSE and panel.missing_files == 0
    for asset, days in panel.days.items():
        assert days.shape == (20,) and int(days.max()) == seal - 1
        assert panel.values[asset].shape == (20, 6) and panel.values[asset].dtype == np.float32
    assert epoch_day_of("2023-12-31") == seal - 1 and epoch_day_of("2024-01-01") == seal
    assert panel.end_position(0, seal - 1) == 20 and panel.end_position(0, seal) == -1
    assert panel.end_position(0, seal - 21) == -1 and panel.end_position(10_000, seal - 1) == -1
    with pytest.raises(common.SealViolationError):
        OhlcvPanel.load(tmp_path / "x_holdout_2024_y", "CN", ["T0000"])


def test_kronos_windows_are_normalised_with_the_context_only():
    from mars_titan.models.rivals_v13.kronos import next_business_day, normalise, stamp_of

    rng = np.random.default_rng(1)
    window = rng.random((12, 6)).astype(np.float32) + 1.0
    scaled, stats = normalise(window, fit_rows=8, clip=5.0)
    changed = window.copy()
    changed[8:] *= 3.0  # el tramo futuro de una ventana de ajuste no toca las estadísticas
    scaled_changed, stats_changed = normalise(changed, fit_rows=8, clip=5.0)
    np.testing.assert_array_equal(stats, stats_changed)
    np.testing.assert_array_equal(scaled[:8], scaled_changed[:8])
    np.testing.assert_allclose(scaled[:8].mean(axis=0), 0.0, atol=1e-5)
    assert float(np.abs(scaled_changed).max()) <= 5.0
    friday = (np.datetime64("2023-06-09") - np.datetime64("1970-01-01")).astype(int)
    assert str(next_business_day(int(friday))) == "2023-06-12"
    assert stamp_of(next_business_day(int(friday))) == (0.0, 0.0, 0.0, 12.0, 6.0)


# ---------------------------------------------------------------------------
# Piezas comunes
# ---------------------------------------------------------------------------


def test_stopping_rule_is_patience_on_validation_ic_without_a_fixed_epoch_count():
    stopper = EarlyStopper(min_epochs=3, patience=2, min_delta=1e-3, max_epochs=50)
    scores = [0.010, 0.030, 0.0305, 0.020]  # la tercera mejora menos que min_delta
    improved = [stopper.update(s) for s in scores]
    assert improved == [True, True, False, False]
    assert stopper.should_stop and stopper.stop_reason == "patience_on_val_ic"
    assert stopper.best_epoch == 2 and stopper.best_score == pytest.approx(0.030)

    early = EarlyStopper(min_epochs=4, patience=1, min_delta=0.0, max_epochs=50)
    assert [early.update(s) for s in (0.05, 0.01, 0.01)] == [True, False, False]
    assert not early.should_stop  # nunca antes del mínimo de épocas
    early.update(0.0)
    assert early.stop_reason == "patience_on_val_ic"

    capped = EarlyStopper(min_epochs=1, patience=99, min_delta=0.0, max_epochs=3)
    for score in (0.1, 0.2, 0.3):
        capped.update(score)
    assert capped.stop_reason == "max_epochs_safety"

    blind = EarlyStopper(min_epochs=1, patience=1, min_delta=0.0, max_epochs=9)
    assert blind.update(float("nan")) is True and blind.best_epoch == 1  # siempre hay un mejor
    restored = EarlyStopper(3, 2, 1e-3, 50)
    restored.load(stopper.state())
    assert restored.state() == stopper.state()


def test_rank_ic_is_spearman_with_ties_and_respects_the_label_mask():
    y = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
    assert common.rank_ic(y**3, y) == pytest.approx(1.0)
    assert common.rank_ic(-y, y) == pytest.approx(-1.0)
    assert common.rank_ic(np.zeros(5), y) == 0.0
    assert np.isnan(common.rank_ic(y[:2], y[:2]))
    tied = np.array([1.0, 1.0, 2.0, 2.0, 3.0])
    shuffled = np.array([4, 3, 2, 1, 0])
    assert common.rank_ic(tied, y) == pytest.approx(common.rank_ic(tied[shuffled], y[shuffled]))
    valid = np.array([True, True, True, True, False])
    spoiled = y.copy()
    spoiled[4] = -9.0
    assert common.rank_ic(y, spoiled, valid) == pytest.approx(1.0)
    summary = common.summarize_ics([0.1, 0.3, float("nan")])
    assert summary["ic"] == pytest.approx(0.2) and summary["sessions"] == 2


def test_every_epoch_visits_each_train_session_exactly_once():
    first = epoch_order(37, seed=5, epoch=0, block=8, mode="block_shuffle")
    again = epoch_order(37, seed=5, epoch=0, block=8, mode="block_shuffle")
    second = epoch_order(37, seed=5, epoch=1, block=8, mode="block_shuffle")
    np.testing.assert_array_equal(first, again)
    assert sorted(first.tolist()) == list(range(37)) == sorted(second.tolist())
    assert first.tolist() != second.tolist() and first.tolist() != list(range(37))
    np.testing.assert_array_equal(
        epoch_order(9, seed=1, epoch=3, block=4, mode="chrono"), np.arange(9)
    )


def test_validation_scale_never_changes_the_ranking_nor_flips_a_rival():
    rng = np.random.default_rng(0)
    score = rng.standard_normal(500)
    y = 0.01 * score + 0.002 * rng.standard_normal(500)
    slope, fallback = fit_val_scale(score, y, np.ones(500, dtype=bool))
    assert slope == pytest.approx(0.01, rel=0.1) and fallback is False
    slope, fallback = fit_val_scale(-score, y, np.ones(500, dtype=bool))
    assert slope > 0.0 and fallback is True


def test_sealed_dates_and_paths_are_refused(data_root, tmp_path):
    with pytest.raises(common.SealViolationError):
        common.assert_days_sealed([19_722, 19_723], where="prueba")
    common.assert_days_sealed([19_722], where="prueba")
    sealed = [dict(day_int=torch.tensor(19_723))]
    with pytest.raises(common.SealViolationError):
        Timeline(dict(train=sealed, val=[], cal=[], eval=[]))
    with pytest.raises(common.SealViolationError):
        run_rival(_config("zero", data_root, tmp_path / "dataset_v11_holdout_2024_x"))
    assert not (tmp_path / "dataset_v11_holdout_2024_x").exists()


def test_catalogue_lists_every_rival_with_origin_and_inputs(capsys):
    launcher = _launcher()
    assert launcher.main(["--list"]) == 0
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [row["rival"] for row in rows] == list(SPECS)
    assert {*CORE_RIVALS, *EXTRA_RIVALS} == set(SPECS)
    by_name = {row["rival"]: row for row in rows}
    assert by_name["master_official"]["origin"] == "oficial"
    assert by_name["master"]["origin"] == "propio"
    assert all(row["inputs"] and row["reference"] for row in rows)


def test_the_launcher_runs_a_rival_end_to_end_from_the_command_line(data_root, tmp_path, capsys):
    launcher = _launcher()
    argv = [
        "--rival=zero",
        "--market=CN",
        "--dataset-arm=v13_moderno_2000",
        f"--data-root={data_root}",
        f"--out-root={tmp_path}",
        "--seed=11",
        "--threads=1",
    ]
    assert launcher.main(argv) == launcher.EXIT_DONE
    summary = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert summary["status"] == "done" and summary["rival"] == "Zero" and summary["seed"] == 11
    assert Path(summary["npz"]).is_file()
    receipt = common.read_json(Path(summary["run_dir"]) / "receipt.json")
    assert receipt["device"] == "cpu"  # sin --device, siempre CPU
    assert launcher.main(["--summary", f"--out-root={tmp_path}"]) == launcher.EXIT_DONE
    (row,) = [json.loads(line) for line in capsys.readouterr().out.strip().splitlines()]
    assert row["rival"] == "Zero" and row["status"] == "done" and row["npz"] == summary["npz"]
    assert row["eval_ic"] == 0.0 and row["blocks"] == []


# ---------------------------------------------------------------------------
# Protección del aprendizaje
# ---------------------------------------------------------------------------


def test_run_rival_refuses_under_the_learning_hold(learning_hold, data_root, tmp_path):
    learning_hold(False)
    with pytest.raises(LearningHoldError):
        run_rival(_config("gru", data_root, tmp_path / "out"))
    assert not (tmp_path / "out").exists()


def test_the_launcher_refuses_under_the_learning_hold(learning_hold, data_root, tmp_path):
    launcher = _launcher()
    learning_hold(False)
    argv = [
        "--rival=gru",
        "--market=CN",
        "--dataset-arm=v13_moderno_2000",
        f"--data-root={data_root}",
        f"--out-root={tmp_path / 'out'}",
    ]
    with pytest.raises(LearningHoldError):
        launcher.main(argv)
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize(
    "module, cls, method",
    [
        ("torch_rivals", "WindowTorchRival", "train_unit"),
        ("master_official", "MasterOfficialRival", "train_unit"),
        ("tabular", "BoostingRival", "train_unit"),
        ("tabular", "RidgeRival", "fit_once"),
        ("kronos", "KronosFineTuneRival", "train_unit"),
    ],
)
def test_fitting_units_refuse_under_the_learning_hold(learning_hold, module, cls, method):
    import importlib

    rival_cls = getattr(importlib.import_module(f"mars_titan.models.rivals_v13.{module}"), cls)
    rival = object.__new__(rival_cls)  # la guarda va antes de leer cualquier estado
    learning_hold(False)
    args = (0, 0) if method == "train_unit" else ()
    with pytest.raises(LearningHoldError):
        getattr(rival, method)(*args)

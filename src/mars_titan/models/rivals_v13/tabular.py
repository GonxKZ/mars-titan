"""Tabular rivals on session rows: null control, ridge and gradient-boosted trees.

All of them read, for each row, the asset features of its own session followed by the market
context of that session (no history window).
"""

from __future__ import annotations

import importlib
import pickle
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch

from mars_titan.models.rivals_v13 import common
from mars_titan.models.rivals_v13.data import SessionFeatures
from mars_titan.models.rivals_v13.engine import Paused, Rival, RunContext
from mars_titan.training.learning_hold import require_learning_allowed

RIDGE_ALPHAS: tuple[float, ...] = (1.0, 10.0, 100.0, 1000.0, 10000.0)
FEATURE_CLIP = 8.0
LABEL_CLIP = 5.0


def tabular_rows(feats: SessionFeatures) -> np.ndarray:
    """`[N, F + M]`: asset features followed by the session market context."""
    ctx = np.broadcast_to(feats.ctx[None, :], (feats.n_assets, feats.ctx.shape[0]))
    return np.concatenate([feats.x, ctx], axis=1)


def session_zscore(y: np.ndarray) -> np.ndarray:
    """Cross-sectional z-score of the labels of one session, clipped (0 when they do not vary)."""
    y64 = np.asarray(y, dtype=np.float64)
    sd = float(y64.std()) if y64.size else 0.0
    if sd <= 1e-8:
        return np.zeros_like(y64)
    return np.clip((y64 - float(y64.mean())) / sd, -LABEL_CLIP, LABEL_CLIP)


class ZeroRival(Rival):
    """Null control: predicts 0 for every row."""

    iterative = False

    def describe(self) -> dict[str, Any]:
        return dict(model="predicción constante 0")

    def predict_session(self, index: int) -> dict[str, Any]:
        return dict(pred=np.zeros(self.ctx.source.get(index).n_assets, dtype=np.float32))


class RidgeRival(Rival):
    """Ridge on every train row, solved exactly from streamed normal equations.

    Same recipe as `RidgeCrossSectionBaseline` (train-standardised features clipped at 8,
    labels z-scored per session, intercept, penalty chosen on validation rank IC with ties
    going to the larger penalty), without holding the train matrix in memory. The solve is
    done in float64, as in that class; predictions are float32.
    """

    iterative = False

    def __init__(self, ctx: RunContext) -> None:
        super().__init__(ctx)
        self.dim = ctx.source.feature_dim + ctx.source.context_dim
        self.mean = np.zeros(self.dim, dtype=np.float64)
        self.std = np.ones(self.dim, dtype=np.float64)
        self.weights: np.ndarray | None = None
        self.intercept = 0.0
        self.alpha: float | None = None
        self.grid: list[dict[str, float]] = []
        self.train_rows = 0

    def n_parameters(self) -> int:
        return self.dim + 1

    def describe(self) -> dict[str, Any]:
        return dict(
            model="ridge (ecuaciones normales exactas sobre todas las filas de train)",
            features=self.dim,
            alphas=list(RIDGE_ALPHAS),
            selected_alpha=self.alpha,
            solve_precision="float64 (predicción en float32)",
        )

    def _standardise(self, x: np.ndarray) -> np.ndarray:
        z = (np.asarray(x, dtype=np.float64) - self.mean) / self.std
        return np.clip(z, -FEATURE_CLIP, FEATURE_CLIP)

    def _checkpoint(self, phase: int, next_index: int, acc: Mapping[str, np.ndarray]) -> None:
        self.ctx.save_state(
            "ridge_fit",
            dict(
                phase=int(phase),
                next_index=int(next_index),
                acc={k: torch.from_numpy(np.asarray(v, dtype=np.float64)) for k, v in acc.items()},
                mean=torch.from_numpy(self.mean),
                std=torch.from_numpy(self.std),
                train_rows=int(self.train_rows),
            ),
        )

    def _pass(self, phase: int, start: int, acc: dict[str, np.ndarray]) -> None:
        lo, hi = self.ctx.timeline.bounds("train")
        for i in range(max(lo, start), hi):
            feats = self.ctx.source.get(i)
            ok = feats.valid
            if int(ok.sum()) >= 2:
                x = tabular_rows(feats)[ok]
                if phase == 1:
                    x64 = x.astype(np.float64)
                    acc["n"] += x64.shape[0]
                    acc["s1"] += x64.sum(axis=0)
                    acc["s2"] += (x64 * x64).sum(axis=0)
                else:
                    z = self._standardise(x)
                    y = session_zscore(feats.y[ok])
                    acc["n"] += z.shape[0]
                    acc["gram"] += z.T @ z
                    acc["zy"] += z.T @ y
                    acc["sz"] += z.sum(axis=0)
                    acc["sy"] += y.sum()
            if i + 1 < hi:
                reason = self.ctx.pause_reason()
                if reason is not None:
                    self._checkpoint(phase, i + 1, acc)
                    raise Paused(reason)
                if self.ctx.save_due():
                    self._checkpoint(phase, i + 1, acc)

    def fit_once(self) -> dict[str, Any]:
        require_learning_allowed("el ajuste ridge de un rival V13")
        saved = self.ctx.load_state("ridge_fit")
        if saved is not None and int(saved["phase"]) == 3:
            self._load_solution(saved)
            return self._fit_info(resumed=True)
        phase, start = 1, 0
        acc: dict[str, np.ndarray] = {}
        if saved is not None:
            phase, start = int(saved["phase"]), int(saved["next_index"])
            acc = {k: v.numpy().copy() for k, v in saved["acc"].items()}
            self.mean, self.std = saved["mean"].numpy().copy(), saved["std"].numpy().copy()
            self.train_rows = int(saved["train_rows"])
        d = self.dim
        if phase == 1:
            if not acc:
                acc = dict(n=np.zeros(()), s1=np.zeros(d), s2=np.zeros(d))
            self._pass(1, start, acc)
            n = float(acc["n"])
            if n < 2:
                raise RuntimeError("ridge: no train rows with a usable label")
            self.mean = acc["s1"] / n
            var = np.maximum(acc["s2"] / n - self.mean * self.mean, 0.0)
            sd = np.sqrt(var)
            self.std = np.where(sd > 1e-6, sd, 1.0)
            self.train_rows = int(n)
            phase, start, acc = 2, 0, {}
        if not acc:
            acc = dict(n=np.zeros(()), gram=np.zeros((d, d)), zy=np.zeros(d), sz=np.zeros(d))
            acc["sy"] = np.zeros(())
        self._pass(2, start, acc)
        self._solve(acc)
        return self._fit_info(resumed=False)

    def _solve(self, acc: Mapping[str, np.ndarray]) -> None:
        n = float(acc["n"])
        z_bar = acc["sz"] / n
        y_bar = float(acc["sy"]) / n
        gram_c = acc["gram"] - n * np.outer(z_bar, z_bar)
        zy_c = acc["zy"] - n * z_bar * y_bar
        lo, hi = self.ctx.timeline.bounds("val")
        val = [self.ctx.source.get(i) for i in range(lo, hi)]
        val_z = [self._standardise(tabular_rows(f)) for f in val]
        best_ic, best = float("-inf"), None
        self.grid = []
        for alpha in sorted(RIDGE_ALPHAS):
            w = np.linalg.solve(gram_c + alpha * np.eye(self.dim), zy_c)
            b = y_bar - float(z_bar @ w)
            ics = [common.rank_ic(z @ w + b, f.y, f.valid) for z, f in zip(val_z, val, strict=True)]
            ic = float(common.summarize_ics(ics)["ic"])
            self.grid.append(dict(alpha=float(alpha), val_rank_ic=ic))
            score = ic if np.isfinite(ic) else float("-inf")
            if best is None or score > best_ic - 1e-12:  # ties go to the larger penalty
                best_ic, best = max(best_ic, score), (float(alpha), w, b)
        assert best is not None
        self.alpha, self.weights, self.intercept = best[0], best[1].astype(np.float64), best[2]
        self.ctx.save_state(
            "ridge_fit",
            dict(
                phase=3,
                next_index=0,
                acc={},
                mean=torch.from_numpy(self.mean),
                std=torch.from_numpy(self.std),
                train_rows=int(self.train_rows),
                weights=torch.from_numpy(self.weights),
                intercept=float(self.intercept),
                alpha=float(self.alpha),
                grid=[dict(g) for g in self.grid],
            ),
        )

    def _load_solution(self, saved: Mapping[str, Any]) -> None:
        self.mean, self.std = saved["mean"].numpy().copy(), saved["std"].numpy().copy()
        self.weights = saved["weights"].numpy().copy()
        self.intercept = float(saved["intercept"])
        self.alpha = float(saved["alpha"])
        self.grid = [dict(g) for g in saved["grid"]]
        self.train_rows = int(saved["train_rows"])

    def _fit_info(self, *, resumed: bool) -> dict[str, Any]:
        return dict(
            backend="normal_equations_float64",
            selected_alpha=self.alpha,
            grid=self.grid,
            train_rows=self.train_rows,
            resumed_solution=resumed,
        )

    def predict_session(self, index: int) -> dict[str, Any]:
        if self.weights is None:
            raise RuntimeError("ridge must be fitted before predicting")
        z = self._standardise(tabular_rows(self.ctx.source.get(index)))
        return dict(pred=(z @ self.weights + self.intercept).astype(np.float32))


BOOSTING_VENV_HINT = (
    "python3.12 -m venv <tools>/boosting/venv && <tools>/boosting/venv/bin/python -m pip install "
    "--only-binary :all: --no-deps lightgbm xgboost"
)
# Hyperparameters of the Qlib Alpha158 benchmarks (microsoft/qlib, examples/benchmarks).
QLIB_LIGHTGBM = dict(
    learning_rate=0.2,
    colsample_bytree=0.8879,
    subsample=0.8789,
    lambda_l1=205.6999,
    lambda_l2=580.9768,
    max_depth=8,
    num_leaves=210,
)
QLIB_XGBOOST = dict(eta=0.0421, colsample_bytree=0.8879, subsample=0.8789, max_depth=8)


def load_boosting_library(tools_dir: Path | str, name: str) -> Any:
    """Import LightGBM or XGBoost from the separate environment kept beside the official clones."""
    for site in sorted(
        (Path(tools_dir) / "boosting" / "venv" / "lib").glob("python3.*/site-packages")
    ):
        if str(site) not in sys.path:
            sys.path.append(str(site))  # at the end: nothing of our environment is replaced
    try:
        return importlib.import_module(name)
    except ImportError as exc:
        raise RuntimeError(f"{name} is not available: {BOOSTING_VENV_HINT} ({exc})") from exc


class BoostingRival(Rival):
    """Gradient-boosted trees grown in stages; each stage is one epoch of the common rule.

    Every train session contributes rows. When the whole train matrix does not fit in the memory
    budget (`tabular_max_gb`), the same fraction of rows is drawn from every session and the
    fraction is reported. Labels are z-scored per session before any row is dropped.
    This class uses scikit-learn; LightGBM and XGBoost are the subclasses below.
    """

    backend = "sklearn_hgb"
    library = "scikit-learn HistGradientBoostingRegressor"
    default_trees_per_stage = 40
    default_lr = 0.05

    def __init__(self, ctx: RunContext) -> None:
        super().__init__(ctx)
        opts = ctx.cfg.options
        self.opts = dict(opts)
        self.dim = ctx.source.feature_dim + ctx.source.context_dim
        self.trees_per_stage = int(opts.get("trees_per_stage", self.default_trees_per_stage))
        self.learning_rate = float(ctx.cfg.lr if ctx.cfg.lr is not None else self.default_lr)
        self.max_gb = float(opts.get("tabular_max_gb", 8.0))
        self.model: Any = None
        self.stages = 0
        self._x: np.ndarray | None = None
        self._y: np.ndarray | None = None
        self.row_fraction = 1.0
        self.train_rows = 0
        self.train_rows_total = 0

    # ---- backend (scikit-learn here)
    def params(self) -> dict[str, Any]:
        return dict(
            learning_rate=self.learning_rate,
            max_depth=int(self.opts.get("max_depth", 6)),
            l2_regularization=float(self.opts.get("l2_reg", 10.0)),
            min_samples_leaf=int(self.opts.get("min_samples_leaf", 200)),
        )

    def _grow(self, target_trees: int) -> None:
        from sklearn.ensemble import HistGradientBoostingRegressor

        if self.model is None:
            self.model = HistGradientBoostingRegressor(
                **self.params(),
                max_iter=target_trees,
                random_state=int(self.cfg.seed),
                early_stopping=False,
                warm_start=True,
            )
        else:
            self.model.set_params(max_iter=target_trees, warm_start=True)
        self.model.fit(self._x, self._y)

    def _predict(self, x: np.ndarray) -> np.ndarray:
        return np.asarray(self.model.predict(x), dtype=np.float32)

    def _export(self) -> bytes:
        return pickle.dumps(self.model, protocol=pickle.HIGHEST_PROTOCOL)

    def _import(self, blob: bytes) -> None:
        # The bytes come from a checkpoint this run wrote itself in its own folder.
        self.model = pickle.loads(blob)  # noqa: S301

    # ---- common
    def n_parameters(self) -> int:
        return 0

    def describe(self) -> dict[str, Any]:
        return dict(
            model=self.library,
            backend=self.backend,
            features=self.dim,
            trees_per_stage=self.trees_per_stage,
            params=self.params(),
            tabular_max_gb=self.max_gb,
            row_fraction=self.row_fraction,
            train_rows_used=self.train_rows,
            train_rows_total=self.train_rows_total,
            labels="z-score por sesión, recortado a 5",
        )

    def _load_train(self) -> None:
        if self._x is not None:
            return
        lo, hi = self.ctx.timeline.bounds("train")
        counts = np.zeros(hi - lo, dtype=np.int64)
        for i in range(lo, hi):
            counts[i - lo] = int(self.ctx.source.get(i).valid.sum())
        total = int(counts.sum())
        budget_rows = int(self.max_gb * 1e9 / (self.dim * 4))
        self.row_fraction = min(1.0, budget_rows / max(total, 1))
        keep = counts.copy()
        if self.row_fraction < 1.0:
            wanted = np.maximum(16, np.ceil(counts * self.row_fraction))
            keep = np.minimum(counts, wanted).astype(np.int64)
        x = np.empty((int(keep.sum()), self.dim), dtype=np.float32)
        y = np.empty(int(keep.sum()), dtype=np.float32)
        cursor = 0
        for i in range(lo, hi):
            k = int(keep[i - lo])
            if k < 2:
                continue
            feats = self.ctx.source.get(i)
            rows = np.nonzero(feats.valid)[0]
            y_z = session_zscore(feats.y[rows])
            if k < rows.shape[0]:
                rng = np.random.default_rng([int(self.cfg.seed), int(i), 15485863])
                pick = np.sort(rng.choice(rows.shape[0], size=k, replace=False))
                rows, y_z = rows[pick], y_z[pick]
            x[cursor : cursor + rows.shape[0]] = tabular_rows(feats)[rows]
            y[cursor : cursor + rows.shape[0]] = y_z
            cursor += rows.shape[0]
        self._x, self._y = np.ascontiguousarray(x[:cursor]), np.ascontiguousarray(y[:cursor])
        self.train_rows, self.train_rows_total = int(cursor), total
        if cursor < 2:
            raise RuntimeError("boosting: no train rows with a usable label")

    def units_per_epoch(self) -> int:
        return 1

    def train_unit(self, epoch: int, pos: int) -> float | None:
        require_learning_allowed("una etapa de árboles de un rival V13")
        del pos
        self._load_train()
        assert self._x is not None and self._y is not None
        self._grow((int(epoch) + 1) * self.trees_per_stage)
        self.stages = int(epoch) + 1
        n = self._x.shape[0]
        probe = np.unique(np.linspace(0, n - 1, num=min(n, 200_000)).astype(np.int64))
        resid = self._y[probe] - self._predict(self._x[probe])
        return float(np.mean(resid.astype(np.float64) ** 2))

    def end_epoch(self, epoch: int, improved: bool) -> dict[str, Any]:
        del improved
        return dict(
            trees=(int(epoch) + 1) * self.trees_per_stage,
            row_fraction=self.row_fraction,
            train_rows_used=self.train_rows,
        )

    def predict_session(self, index: int) -> dict[str, Any]:
        if self.model is None:
            raise RuntimeError("boosting must be fitted before predicting")
        return dict(pred=self._predict(tabular_rows(self.ctx.source.get(index))))

    def state_dict(self) -> dict[str, Any]:
        blob = self._export()
        return dict(
            backend=self.backend,
            stages=int(self.stages),
            model_bytes=torch.frombuffer(bytearray(blob), dtype=torch.uint8).clone(),
            row_fraction=float(self.row_fraction),
            train_rows=int(self.train_rows),
            train_rows_total=int(self.train_rows_total),
        )

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        if state["backend"] != self.backend:
            raise RuntimeError(f"checkpoint backend {state['backend']!r} != {self.backend!r}")
        self._import(state["model_bytes"].numpy().tobytes())
        self.stages = int(state["stages"])
        self.row_fraction = float(state["row_fraction"])
        self.train_rows = int(state["train_rows"])
        self.train_rows_total = int(state["train_rows_total"])


class LightGBMRival(BoostingRival):
    """LightGBM (official library) with the hyperparameters of the Qlib Alpha158 benchmark."""

    backend = "lightgbm"
    library = "LightGBM"
    default_trees_per_stage = 25
    default_lr = float(QLIB_LIGHTGBM["learning_rate"])

    def __init__(self, ctx: RunContext) -> None:
        super().__init__(ctx)
        self.lgb = load_boosting_library(ctx.cfg.tools_dir, "lightgbm")
        self.library = f"LightGBM {self.lgb.__version__}"
        self._dataset: Any = None
        self._model_str = ""

    def params(self) -> dict[str, Any]:
        out: dict[str, Any] = dict(QLIB_LIGHTGBM, objective="regression")
        out["learning_rate"] = self.learning_rate
        for key in ("max_depth", "num_leaves", "lambda_l1", "lambda_l2", "min_data_in_leaf"):
            if key in self.opts:
                out[key] = self.opts[key]
        out.update(
            num_threads=int(self.cfg.threads),
            seed=int(self.cfg.seed),
            deterministic=True,
            force_row_wise=True,
            verbosity=-1,
        )
        return out

    def _grow(self, target_trees: int) -> None:
        if self._dataset is None:
            self._dataset = self.lgb.Dataset(self._x, label=self._y, free_raw_data=False)
        done = self.model.num_trees() if self.model is not None else 0
        # Always continue from the saved text, so a resumed run repeats the same arithmetic.
        start = self.lgb.Booster(model_str=self._model_str) if self._model_str else None
        booster = self.lgb.train(
            self.params(), self._dataset, num_boost_round=target_trees - done, init_model=start
        )
        self._import(booster.model_to_string().encode("utf-8"))

    def _predict(self, x: np.ndarray) -> np.ndarray:
        return np.asarray(self.model.predict(x), dtype=np.float32)

    def _export(self) -> bytes:
        return self._model_str.encode("utf-8")

    def _import(self, blob: bytes) -> None:
        self._model_str = blob.decode("utf-8")
        self.model = self.lgb.Booster(model_str=self._model_str)


class XGBoostRival(BoostingRival):
    """XGBoost (official library) with the hyperparameters of the Qlib Alpha158 benchmark."""

    backend = "xgboost"
    library = "XGBoost"
    default_trees_per_stage = 50
    default_lr = float(QLIB_XGBOOST["eta"])

    def __init__(self, ctx: RunContext) -> None:
        super().__init__(ctx)
        self.xgb = load_boosting_library(ctx.cfg.tools_dir, "xgboost")
        self.library = f"XGBoost {self.xgb.__version__}"
        self._matrix: Any = None
        self._raw = b""

    def params(self) -> dict[str, Any]:
        out: dict[str, Any] = dict(QLIB_XGBOOST, objective="reg:squarederror", eval_metric="rmse")
        out["eta"] = self.learning_rate
        for key in ("max_depth", "reg_lambda", "reg_alpha", "min_child_weight"):
            if key in self.opts:
                out[key] = self.opts[key]
        out.update(
            nthread=int(self.cfg.threads), seed=int(self.cfg.seed), tree_method="hist", verbosity=0
        )
        return out

    def _grow(self, target_trees: int) -> None:
        if self._matrix is None:
            self._matrix = self.xgb.QuantileDMatrix(self._x, label=self._y)
        done = self.model.num_boosted_rounds() if self.model is not None else 0
        booster = self.xgb.train(
            self.params(), self._matrix, num_boost_round=target_trees - done, xgb_model=self.model
        )
        self._import(bytes(booster.save_raw("json")))

    def _predict(self, x: np.ndarray) -> np.ndarray:
        return np.asarray(self.model.inplace_predict(x), dtype=np.float32)

    def _export(self) -> bytes:
        return self._raw

    def _import(self, blob: bytes) -> None:
        self._raw = bytes(blob)
        self.model = self.xgb.Booster(params=self.params())
        self.model.load_model(bytearray(self._raw))

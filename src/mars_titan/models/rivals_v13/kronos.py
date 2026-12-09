"""Kronos (Shi et al., AAAI 2026) on daily OHLCV candles, with the official code and weights.

Zero-shot and fine-tuned variants share the official inference: the last `lookback` candles of
each asset up to the session day are normalised with their own mean and deviation, tokenised by
the official tokenizer and continued autoregressively by the official predictor.

Important for a clean comparison: the paper states that "the pre-training data for Kronos
extends up to June 2024" (arXiv:2508.02739, forecasting task setup) and lists Shanghai and
NASDAQ among the exchanges seen in pre-training. The official weights have therefore seen
candles of our validation, calibration and evaluation periods (all before 2024).

Raw candles are read only from the prepared price files, filtered to dates before 2024.
"""

from __future__ import annotations

import datetime as dt
import math
import os
import sys
import types
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch

from mars_titan.models.rivals_v13 import common
from mars_titan.models.rivals_v13.engine import Rival, RunContext
from mars_titan.models.rivals_v13.official import (
    load_file_as_module,
    sha256_of,
    verify_pinned_files,
)
from mars_titan.training.learning_hold import require_learning_allowed

OFFICIAL_REPO = "https://github.com/shiyu-coder/Kronos"
OFFICIAL_COMMIT = "67b630e67f6a18c9e9be918d9b4337c960db1e9a"
OFFICIAL_LICENSE = "MIT"
OFFICIAL_SHA256: dict[str, str] = {
    "model/kronos.py": "0a5f90282e2039c2de0771473419715c845def154896dbd0f5747837e6241032",
    "model/module.py": "a07edbadc0e96804c8158c021bbc6063bb7cc43b34d7fc470d5c8ff2005a409f",
}
PRETRAIN_DATA_END = "2024-06"
PRETRAIN_NOTE = (
    "Los pesos oficiales se preentrenaron con velas hasta junio de 2024 (arXiv:2508.02739), "
    "incluidas bolsas de EE. UU. y China: han visto los periodos de validación, calibración y "
    "evaluación de V13. La comparación con Kronos no es limpia y le favorece."
)
# Official weights (Hugging Face, organisation NeoQuasar), pinned by revision and file hash.
WEIGHTS: dict[str, dict[str, Any]] = {
    "Kronos-mini": dict(
        revision="f4e68697d9d5aed55cef5c96aabc3376bcad9f81",
        sha256="a7d5f37e2e9fbd9891f7d7d4f72574512dd1f704fee14223e0a8cd0fbf54197c",
    ),
    "Kronos-small": dict(
        revision="901c26c1332695a2a8f243eb2f37243a37bea320",
        sha256="b082dfcbd8e8c142a725c8bbb99781802f38fec81210e13479effb32b3c3e020",
    ),
    "Kronos-base": dict(
        revision="2b554741eca47781b64468546e77fef3e85130e6",
        sha256="abff193acab6db1a0368e9773e75799d11403b6d054ee6d5f0a11aeabc5f4b83",
    ),
    "Kronos-Tokenizer-2k": dict(
        revision="26966d0035065a0cae0ebad7af8ece35bc1fb51c",
        sha256="b97ec46b3b72160509e289183eaf7bdf5f0dac5bb9b49522f6d46638a99a8717",
    ),
    "Kronos-Tokenizer-base": dict(
        revision="0e0117387f39004a9016484a186a908917e22426",
        sha256="59d85f6af76a2c3b8240ea06cb21db4213b4eeca053f246b23e29cf832fc6bee",
    ),
}
MODELS: dict[str, dict[str, Any]] = {
    "mini": dict(predictor="Kronos-mini", tokenizer="Kronos-Tokenizer-2k", max_context=2048),
    "small": dict(predictor="Kronos-small", tokenizer="Kronos-Tokenizer-base", max_context=512),
    "base": dict(predictor="Kronos-base", tokenizer="Kronos-Tokenizer-base", max_context=512),
}
DEFAULT_OHLCV_ROOT = (
    "/home/gonzalo/.local/state/mars-titan/history-2000-20261007/materialization/"
    "prepared-v3.1/prepared"
)
SEAL_DATE = "2024-01-01"
VENV_HINT = (
    "python3.12 -m venv <tools>/Kronos/venv && <tools>/Kronos/venv/bin/python -m pip install "
    "--only-binary :all: einops==0.8.1 huggingface_hub==0.33.1 safetensors==0.6.2 tqdm==4.67.1"
)
PRICE_COLUMNS = ("open", "high", "low", "close", "volume")
EPOCH = dt.date(1970, 1, 1)


def load_official_kronos(tools_dir: Path | str) -> Any:
    """Official `model/kronos.py` as a module, with its pinned hashes checked.

    Its four small dependencies that our environment lacks (einops, huggingface_hub, safetensors,
    tqdm) come from the separate virtual environment inside the clone, appended at the end of
    the import path so that nothing of our environment is replaced.
    """
    root = Path(tools_dir) / "Kronos"
    verify_pinned_files(root, OFFICIAL_SHA256)
    for site in sorted((root / "venv" / "lib").glob("python3.*/site-packages")):
        if str(site) not in sys.path:
            sys.path.append(str(site))
    os.environ.setdefault("HF_HUB_OFFLINE", "1")  # weights are local files; never the network
    try:
        module = load_file_as_module("mars_titan_official_kronos_module", root / "model/module.py")
    except ImportError as exc:
        raise RuntimeError(
            f"Kronos needs its separate environment in {root / 'venv'}: {VENV_HINT} ({exc})"
        ) from exc
    package = types.ModuleType("model")
    package.module = module  # type: ignore[attr-defined]
    path_before = list(sys.path)
    try:
        kronos = load_file_as_module(
            "mars_titan_official_kronos",
            root / "model/kronos.py",
            aliases={"model": package, "model.module": module},
        )
    except ImportError as exc:
        raise RuntimeError(
            f"Kronos needs its separate environment in {root / 'venv'}: {VENV_HINT} ({exc})"
        ) from exc
    finally:
        sys.path[:] = path_before  # the official file appends "../" to the import path
    return kronos


def weights_folder(weights_dir: Path | str, name: str) -> Path:
    """Folder of one official weight file, after checking its pinned SHA-256."""
    folder = Path(weights_dir) / name
    path = folder / "model.safetensors"
    if not path.is_file():
        raise FileNotFoundError(
            f"official weights not found: {path} (https://huggingface.co/NeoQuasar/{name}, "
            f"revision {WEIGHTS[name]['revision']})"
        )
    got = sha256_of(path)
    if got != WEIGHTS[name]["sha256"]:
        raise RuntimeError(f"{path}: sha256 {got} differs from the pinned official weights")
    return folder


def epoch_day_of(session: str) -> int:
    return (dt.date.fromisoformat(session[:10]) - EPOCH).days


def next_business_day(day: int) -> dt.date:
    """Calendar day after `day` skipping weekends: known in advance, no future data involved."""
    date = EPOCH + dt.timedelta(days=int(day) + 1)
    while date.weekday() >= 5:
        date += dt.timedelta(days=1)
    return date


def stamp_of(date: dt.date) -> tuple[float, float, float, float, float]:
    """Official time features of a daily candle: minute, hour, weekday, day, month."""
    return (0.0, 0.0, float(date.weekday()), float(date.day), float(date.month))


class OhlcvPanel:
    """Daily candles per asset id: open, high, low, close, volume and amount, before 2024 only."""

    def __init__(self) -> None:
        self.days: dict[int, np.ndarray] = {}
        self.values: dict[int, np.ndarray] = {}  # [L, 6] float32
        self.stamps: dict[int, np.ndarray] = {}  # [L, 5] float32
        self.missing_files = 0
        self.dropped_rows = 0

    @classmethod
    def load(cls, root: Path | str, market: str, tickers: list[str]) -> OhlcvPanel:
        import pyarrow.dataset as pa_ds

        common.refuse_sealed_paths(root)
        panel = cls()
        base = Path(root) / str(market).upper()
        for asset_id, ticker in enumerate(tickers):
            path = base / ticker / "prices.parquet"
            if not path.is_file():
                panel.missing_files += 1
                continue
            table = pa_ds.dataset(str(path), format="parquet").to_table(
                columns=["session", *PRICE_COLUMNS], filter=pa_ds.field("session") < SEAL_DATE
            )
            if table.num_rows == 0:
                continue
            sessions = [str(s) for s in table["session"].to_pylist()]
            days = np.asarray([epoch_day_of(s) for s in sessions], dtype=np.int64)
            common.assert_days_sealed(days, where=f"OHLCV of {ticker}")
            cols = [
                np.asarray(table[c].to_numpy(zero_copy_only=False), dtype=np.float64)
                for c in PRICE_COLUMNS
            ]
            ohlcv = np.stack(cols, axis=1)
            ok = np.isfinite(ohlcv).all(axis=1) & (ohlcv[:, :4] > 0).all(axis=1)
            panel.dropped_rows += int((~ok).sum())
            days, ohlcv = days[ok], ohlcv[ok]
            if days.size == 0:
                continue
            if days.size > 1 and bool(np.any(np.diff(days) <= 0)):
                raise ValueError(f"OHLCV of {ticker}: sessions are not strictly increasing")
            amount = ohlcv[:, :4].mean(axis=1) * ohlcv[:, 4]  # as the official predictor does
            panel.days[asset_id] = days
            panel.values[asset_id] = np.concatenate([ohlcv, amount[:, None]], axis=1).astype(
                np.float32
            )
            panel.stamps[asset_id] = np.asarray(
                [stamp_of(EPOCH + dt.timedelta(days=int(d))) for d in days], dtype=np.float32
            )
        return panel

    def end_position(self, asset_id: int, day: int) -> int:
        """Index just past the candle of `day` for the asset, or -1 when it has none that day."""
        days = self.days.get(int(asset_id))
        if days is None:
            return -1
        pos = int(np.searchsorted(days, int(day)))
        return pos + 1 if pos < days.shape[0] and int(days[pos]) == int(day) else -1


def normalise(window: np.ndarray, *, fit_rows: int, clip: float) -> tuple[np.ndarray, np.ndarray]:
    """Official instance normalisation: statistics of the first `fit_rows` rows, then clipping."""
    mean = window[:fit_rows].mean(axis=0)
    std = window[:fit_rows].std(axis=0)
    scaled = np.clip((window - mean) / (std + 1e-5), -clip, clip)
    return scaled.astype(np.float32), np.stack([mean, std + 1e-5]).astype(np.float32)


class KronosZeroShotRival(Rival):
    """Official pre-trained Kronos used as it is: no parameter is fitted."""

    iterative = False

    def __init__(self, ctx: RunContext) -> None:
        super().__init__(ctx)
        opts = ctx.cfg.options
        self.kind = str(opts.get("kronos_model", "small"))
        if self.kind not in MODELS:
            raise ValueError(f"unknown kronos_model {self.kind!r}; valid: {sorted(MODELS)}")
        entry = MODELS[self.kind]
        self.lookback = int(opts.get("kronos_lookback", 90))  # official fine-tuning config
        self.pred_len = int(opts.get("kronos_pred_len", 1))  # the label is the next session
        self.sample_count = int(opts.get("kronos_sample_count", 5))
        self.temperature = float(opts.get("kronos_T", 0.6))
        self.top_p = float(opts.get("kronos_top_p", 0.9))
        self.top_k = int(opts.get("kronos_top_k", 0))
        self.clip = float(opts.get("kronos_clip", 5.0))
        self.series_per_batch = int(opts.get("kronos_batch", 512))
        self.max_context = int(entry["max_context"])
        if self.lookback + self.pred_len > self.max_context:
            raise ValueError(f"kronos_lookback {self.lookback} exceeds the model context")
        self.official = load_official_kronos(ctx.cfg.tools_dir)
        tok_dir = weights_folder(ctx.cfg.weights_dir, entry["tokenizer"])
        mod_dir = weights_folder(ctx.cfg.weights_dir, entry["predictor"])
        self.tokenizer = self.official.KronosTokenizer.from_pretrained(str(tok_dir))
        self.model = self.official.Kronos.from_pretrained(str(mod_dir))
        self.tokenizer = self.tokenizer.to(self.device).eval()
        self.model = self.model.to(self.device).eval()
        for name, module in (("tokenizer", self.tokenizer), ("predictor", self.model)):
            common.assert_fp32_module(module, name=f"Kronos {name}")
        self.ohlcv_root = str(opts.get("ohlcv_root", DEFAULT_OHLCV_ROOT))
        self.panel = OhlcvPanel.load(self.ohlcv_root, ctx.timeline.market, ctx.timeline.tickers)
        if not self.panel.days:
            raise RuntimeError(f"no OHLCV candles found under {self.ohlcv_root}")
        self.first_candle_day = min(int(d[0]) for d in self.panel.days.values())
        self.last_candle_day = max(int(d[-1]) for d in self.panel.days.values())

    def n_parameters(self) -> int:
        return common.count_parameters(self.model)

    def describe(self) -> dict[str, Any]:
        entry = MODELS[self.kind]
        return dict(
            model=f"Kronos-{self.kind} (oficial)",
            repo=OFFICIAL_REPO,
            commit=OFFICIAL_COMMIT,
            license=OFFICIAL_LICENSE,
            files_sha256=dict(OFFICIAL_SHA256),
            weights={
                name: dict(WEIGHTS[name], hub=f"NeoQuasar/{name}")
                for name in (entry["predictor"], entry["tokenizer"])
            },
            tokenizer_parameters=common.count_parameters(self.tokenizer),
            pretrain_data_end=PRETRAIN_DATA_END,
            pretrain_note=PRETRAIN_NOTE,
            lookback=self.lookback,
            pred_len=self.pred_len,
            sample_count=self.sample_count,
            temperature=self.temperature,
            top_p=self.top_p,
            top_k=self.top_k,
            clip=self.clip,
            heads="oc_ret: cierre/apertura previstos - 1 (definición de la etiqueta); "
            "cc_ret: cierre previsto/último cierre - 1; cc_z: señal oficial normalizada. "
            "Se usa la de mayor IC de validación",
            ohlcv_tickers=len(self.panel.days),
            ohlcv_missing_files=self.panel.missing_files,
            ohlcv_dropped_rows=self.panel.dropped_rows,
            ohlcv_first_day=self.first_candle_day,
            ohlcv_last_day=self.last_candle_day,
        )

    def fit_once(self) -> dict[str, Any]:
        return dict(fitted_parameters=0, pretrain_data_end=PRETRAIN_DATA_END, note=PRETRAIN_NOTE)

    # ---- inference shared by the zero-shot and the fine-tuned variants
    def _session_inputs(
        self, index: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        feats = self.ctx.source.get(index)
        day = feats.day
        rows, xs, stats, stamps, closes = [], [], [], [], []
        for row, asset in enumerate(feats.ids.tolist()):
            end = self.panel.end_position(asset, day)
            if end < self.lookback:
                continue
            window = self.panel.values[asset][end - self.lookback : end]
            scaled, stat = normalise(window, fit_rows=self.lookback, clip=self.clip)
            rows.append(row)
            xs.append(scaled)
            stats.append(stat)
            closes.append(float(window[-1, 3]))
            stamps.append(self.panel.stamps[asset][end - self.lookback : end])
        future = []
        date = EPOCH + dt.timedelta(days=int(day))
        for _ in range(self.pred_len):
            date = next_business_day((date - EPOCH).days)
            future.append(stamp_of(date))
        y_stamp = np.asarray(future, dtype=np.float32)
        if not rows:
            empty = np.zeros((0, self.lookback, 6), dtype=np.float32)
            return (
                np.zeros(0, dtype=np.int64),
                empty,
                np.zeros((0, 2, 6), np.float32),
                empty,
                y_stamp,
                np.zeros(0, dtype=np.float64),
            )
        return (
            np.asarray(rows, dtype=np.int64),
            np.stack(xs),
            np.stack(stats),
            np.stack(stamps),
            y_stamp,
            np.asarray(closes, dtype=np.float64),
        )

    def predict_session(self, index: int) -> dict[str, Any]:
        feats = self.ctx.source.get(index)
        n = feats.n_assets
        heads = {k: np.zeros(n, dtype=np.float32) for k in ("oc_ret", "cc_ret", "cc_z")}
        covered = np.zeros(n, dtype=bool)
        rows, x, stats, stamps, y_stamp, last_close = self._session_inputs(index)
        if rows.size == 0:
            return dict(candidates=heads, covered=covered)
        common.assert_no_autocast(self.device)
        self.model.eval()
        saved_rng = common.rng_snapshot(self.device)  # sampling must not disturb training
        torch.manual_seed((int(self.cfg.seed) * 1_000_003 + int(feats.day)) % (2**31))
        try:
            chunks = []
            for lo in range(0, rows.size, self.series_per_batch):
                hi = min(rows.size, lo + self.series_per_batch)
                xb = torch.from_numpy(x[lo:hi]).to(self.device)
                sb = torch.from_numpy(stamps[lo:hi]).to(self.device)
                yb = torch.from_numpy(y_stamp).to(self.device).unsqueeze(0).expand(hi - lo, -1, -1)
                out = self.official.auto_regressive_inference(
                    self.tokenizer,
                    self.model,
                    xb,
                    sb,
                    yb,
                    self.max_context,
                    self.pred_len,
                    clip=self.clip,
                    T=self.temperature,
                    top_k=self.top_k,
                    top_p=self.top_p,
                    sample_count=self.sample_count,
                )
                chunks.append(np.asarray(out[:, -self.pred_len :, :], dtype=np.float64))
        finally:
            common.rng_restore(saved_rng, self.device)
        pred = np.concatenate(chunks, axis=0)  # [B, pred_len, 6] in normalised units
        mean, std = stats[:, 0].astype(np.float64), stats[:, 1].astype(np.float64)
        last_close_z = x[:, -1, 3].astype(np.float64)
        open_next = pred[:, 0, 0] * std[:, 0] + mean[:, 0]
        close_last = pred[:, -1, 3] * std[:, 3] + mean[:, 3]
        with np.errstate(divide="ignore", invalid="ignore"):
            oc = np.where(open_next > 0, close_last / open_next - 1.0, 0.0)
            cc = np.where(last_close > 0, close_last / last_close - 1.0, 0.0)
        heads["oc_ret"][rows] = np.nan_to_num(oc, nan=0.0, posinf=0.0, neginf=0.0)
        heads["cc_ret"][rows] = np.nan_to_num(cc, nan=0.0, posinf=0.0, neginf=0.0)
        heads["cc_z"][rows] = pred[:, -1, 3] - last_close_z  # official signal of qlib_test.py
        covered[rows] = True
        return dict(candidates=heads, covered=covered)


class KronosFineTuneRival(KronosZeroShotRival):
    """Official predictor fine-tuning (next-token loss) on train-period candles.

    Recipe of `finetune/train_predictor.py`: windows of `lookback + predict_window + 1` candles
    normalised with the statistics of their first `lookback` rows, tokens from the frozen official
    tokenizer, AdamW (betas 0.9/0.95, weight decay 0.1), gradient norm clipped at 3. One epoch is
    a fixed number of batches drawn from every window that ends inside the train period, as in
    the official script. What differs: training stops by the rule common to every rival and the
    learning rate follows it (the official one-cycle schedule needs a fixed number of epochs),
    and the tokenizer is kept as published (its own fine-tuning stage is not run).
    """

    iterative = True
    default_lr = 4e-5
    default_weight_decay = 0.1
    grad_clip_norm = 3.0
    lr_patience = 2
    lr_decay = 0.5
    min_lr_scale = 1.0 / 16.0

    def __init__(self, ctx: RunContext) -> None:
        super().__init__(ctx)
        opts = ctx.cfg.options
        cfg = ctx.cfg
        self.predict_window = int(opts.get("kronos_predict_window", 10))
        self.batch_size = int(opts.get("kronos_batch_size", 50))
        self.iters_per_epoch = int(opts.get("kronos_iters_per_epoch", 2000))
        self.base_lr = float(cfg.lr if cfg.lr is not None else self.default_lr)
        self.weight_decay = float(
            cfg.weight_decay if cfg.weight_decay is not None else self.default_weight_decay
        )
        self.warmup_steps = int(opts.get("warmup_steps", round(0.9 * self.iters_per_epoch)))
        self.window = self.lookback + self.predict_window + 1
        if self.window > self.max_context:
            raise ValueError("kronos_lookback + kronos_predict_window exceed the model context")
        train_lo, train_hi = ctx.timeline.bounds("train")
        self.train_last_day = int(ctx.timeline.days[train_hi - 1])
        assets, counts = [], []
        for asset, days in sorted(self.panel.days.items()):
            usable = int(np.searchsorted(days, self.train_last_day, side="right"))
            if usable >= self.window:
                assets.append(asset)
                counts.append(usable - self.window + 1)
        if not assets:
            raise RuntimeError("no train-period window of candles is long enough to fine-tune")
        self._assets = np.asarray(assets, dtype=np.int64)
        self._cum = np.concatenate(([0], np.cumsum(counts))).astype(np.int64)
        self.train_windows = int(self._cum[-1])
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.base_lr,
            betas=(0.9, 0.95),
            weight_decay=self.weight_decay,
        )
        self.lr_scale = 1.0
        self.epochs_since_best = 0
        self.steps = 0
        self.nonfinite_losses = 0

    def describe(self) -> dict[str, Any]:
        return dict(
            super().describe(),
            fine_tuning="predictor (receta oficial de finetune/train_predictor.py)",
            tokenizer="oficial, congelado (no se ejecuta su etapa de ajuste)",
            predict_window=self.predict_window,
            batch_size=self.batch_size,
            iters_per_epoch=self.iters_per_epoch,
            samples_per_epoch=self.batch_size * self.iters_per_epoch,
            train_windows=self.train_windows,
            train_assets=int(self._assets.shape[0]),
            train_last_day=self.train_last_day,
            optimizer="AdamW(betas=(0.9, 0.95))",
            lr=self.base_lr,
            weight_decay=self.weight_decay,
            grad_clip_norm=self.grad_clip_norm,
            lr_schedule=f"lineal de lr/10 a lr en {self.warmup_steps} pasos; x{self.lr_decay} "
            f"tras {self.lr_patience} épocas sin mejora de la IC de validación",
        )

    def fit_once(self) -> dict[str, Any]:
        raise RuntimeError("the fine-tuned Kronos trains by epochs")

    def units_per_epoch(self) -> int:
        return int(self.iters_per_epoch)

    def _batch(self, epoch: int, pos: int) -> tuple[torch.Tensor, torch.Tensor]:
        rng = np.random.default_rng([int(self.cfg.seed), int(epoch), int(pos), 32452843])
        picks = rng.integers(0, self.train_windows, size=self.batch_size)
        xs, stamps = [], []
        for pick in picks.tolist():
            k = int(np.searchsorted(self._cum, pick, side="right") - 1)
            asset = int(self._assets[k])
            start = pick - int(self._cum[k])
            window = self.panel.values[asset][start : start + self.window]
            scaled, _ = normalise(window, fit_rows=self.lookback, clip=self.clip)
            xs.append(scaled)
            stamps.append(self.panel.stamps[asset][start : start + self.window])
        return (
            torch.from_numpy(np.stack(xs)).to(self.device),
            torch.from_numpy(np.stack(stamps)).to(self.device),
        )

    def _set_lr(self) -> float:
        warm = 1.0
        if self.warmup_steps > 0 and self.steps < self.warmup_steps:
            warm = 0.1 + 0.9 * (self.steps + 1) / self.warmup_steps
        lr = self.base_lr * self.lr_scale * warm
        for group in self.optimizer.param_groups:
            group["lr"] = lr
        return lr

    def train_unit(self, epoch: int, pos: int) -> float | None:
        require_learning_allowed("un paso de ajuste fino de Kronos")
        common.assert_no_autocast(self.device)
        batch_x, batch_stamp = self._batch(epoch, pos)
        with torch.no_grad():
            token_0, token_1 = self.tokenizer.encode(batch_x, half=True)
        self.model.train()
        self._set_lr()
        logits = self.model(token_0[:, :-1], token_1[:, :-1], batch_stamp[:, :-1, :])
        loss, _, _ = self.model.head.compute_loss(
            logits[0], logits[1], token_0[:, 1:], token_1[:, 1:]
        )
        value = float(loss.detach())
        if not math.isfinite(value):
            self.nonfinite_losses += 1
            if self.nonfinite_losses > 50:
                raise FloatingPointError("Kronos fine-tuning: more than 50 non-finite losses")
            return None
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=self.grad_clip_norm)
        self.optimizer.step()
        self.steps += 1
        return value

    def end_epoch(self, epoch: int, improved: bool) -> dict[str, Any]:
        del epoch
        if improved:
            self.epochs_since_best = 0
        else:
            self.epochs_since_best += 1
            if self.epochs_since_best >= self.lr_patience:
                self.lr_scale = max(self.min_lr_scale, self.lr_scale * self.lr_decay)
                self.epochs_since_best = 0
        return dict(lr=self.base_lr * self.lr_scale, nonfinite_losses=self.nonfinite_losses)

    def state_dict(self) -> dict[str, Any]:
        return dict(
            model={k: v.detach().cpu() for k, v in self.model.state_dict().items()},
            optimizer=self.optimizer.state_dict(),
            lr_scale=float(self.lr_scale),
            epochs_since_best=int(self.epochs_since_best),
            steps=int(self.steps),
            nonfinite_losses=int(self.nonfinite_losses),
        )

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        self.model.load_state_dict(state["model"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.lr_scale = float(state["lr_scale"])
        self.epochs_since_best = int(state["epochs_since_best"])
        self.steps = int(state["steps"])
        self.nonfinite_losses = int(state["nonfinite_losses"])
        common.assert_fp32_module(self.model, name="Kronos predictor")

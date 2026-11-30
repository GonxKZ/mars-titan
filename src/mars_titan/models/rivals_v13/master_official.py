"""Official MASTER (Li et al., AAAI 2024) on V13 sessions.

The network is the unmodified class `MASTER` of `master.py` in SJTU-DMTai/MASTER (the
repository SJTU-Quant/MASTER redirects to), and the label processing uses the official
`drop_extreme` and `zscore` of `base_model.py`. What is ours is only the adapter:

* the input `[N, T, F]` is the causal window of the last T sessions aligned by `asset_ids`
  (absent asset -> zeros and presence flag 0), followed by the market vector the gate reads;
* features go through a median/MAD scaling fitted on train sessions and clipped at 3, the
  preprocessing the official pipeline applies (RobustZScoreNorm + Fillna);
* training stops by the rule common to every rival (patience on validation IC) instead of the
  official training-loss threshold.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch
from torch import nn

from mars_titan.models.rivals_v13 import common
from mars_titan.models.rivals_v13.official import load_file_as_module, verify_pinned_files
from mars_titan.models.rivals_v13.torch_rivals import MIN_VALID_ROWS, WindowTorchRival
from mars_titan.training.learning_hold import require_learning_allowed

OFFICIAL_REPO = "https://github.com/SJTU-DMTai/MASTER"
OFFICIAL_COMMIT = "de8f58557096abde4216a701b35fc4368158d111"
OFFICIAL_LICENSE = "MIT"
OFFICIAL_SHA256: dict[str, str] = {
    "master.py": "e5e798952c9636c8c43fc91cff51a6dbbebc009b99d16a1ae090be32d0744fe4",
    "base_model.py": "116322431b83194234390a5929cd98883afb8fac2b1eaffb3d01556b9f5d691a",
}


def load_official_master(tools_dir: Path | str) -> tuple[Any, Any]:
    """Return the official modules `(master, base_model)` after checking their pinned hashes."""
    root = Path(tools_dir) / "MASTER"
    verify_pinned_files(root, OFFICIAL_SHA256)
    base = load_file_as_module("mars_titan_official_master_base_model", root / "base_model.py")
    master = load_file_as_module(
        "mars_titan_official_master", root / "master.py", aliases={"base_model": base}
    )
    return master, base


class MasterOfficialRival(WindowTorchRival):
    """Official MASTER with its published hyperparameters (d_model 256, heads 4/2, dropout 0.5)."""

    default_lr = 1e-5  # official main.py and Qlib workflow
    default_weight_decay = 0.0  # official optimiser is plain Adam
    default_d_model = 256
    default_dropout = 0.5
    default_beta = 2.0  # official value for the large universe (CSI800); 5 for CSI300
    grad_clip_value = 3.0
    warmup_steps = 0  # official: constant learning rate
    lr_patience = 0

    def __init__(self, ctx: Any) -> None:
        self._official, self._official_base = load_official_master(ctx.cfg.tools_dir)
        self.beta = float(ctx.cfg.options.get("beta", self.default_beta))
        super().__init__(ctx)

    def build_model(self) -> nn.Module:
        d_feat = self.builder.input_dim
        return self._official.MASTER(
            d_feat=d_feat,
            d_model=self.d_model,
            t_nhead=4,
            s_nhead=2,
            T_dropout_rate=self.dropout,
            S_dropout_rate=self.dropout,
            gate_input_start_index=d_feat,
            gate_input_end_index=d_feat + self.builder.context_dim,
            beta=self.beta,
        )

    def build_optimizer(self) -> torch.optim.Optimizer:
        return torch.optim.Adam(self.model.parameters(), lr=self.base_lr)

    def describe(self) -> dict[str, Any]:
        return dict(
            model="MASTER (oficial, master.py)",
            repo=OFFICIAL_REPO,
            commit=OFFICIAL_COMMIT,
            license=OFFICIAL_LICENSE,
            files_sha256=dict(OFFICIAL_SHA256),
            lookback=self.builder.lookback,
            d_feat=self.builder.input_dim,
            d_gate_input=self.builder.context_dim,
            d_model=self.d_model,
            t_nhead=4,
            s_nhead=2,
            dropout=self.dropout,
            beta=self.beta,
            optimizer="Adam",
            lr=self.base_lr,
            grad_clip_value=self.grad_clip_value,
            loss="MSE sobre etiqueta con DropExtreme 5 % + CSZScoreNorm (funciones oficiales)",
            features="RobustZScoreNorm ajustado en train (mediana/MAD, recorte 3) + ausentes a 0",
            lr_schedule="constante (como el oficial)",
            train_order=self.cfg.train_order,
            shuffle_block=self.cfg.shuffle_block,
        )

    def tensors(self, index: int) -> dict[str, torch.Tensor]:
        batch = super().tensors(index)
        stock = batch["x"].transpose(0, 1)  # the official model reads [N, T, F]
        market = batch["ctx"].unsqueeze(0).expand(stock.shape[0], stock.shape[1], -1)
        batch["x"] = torch.cat([stock, market], dim=-1)  # [N, T, d_feat + d_gate_input]
        return batch

    def forward(self, batch: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        return dict(pred=self.model(batch["x"]))

    def clip_gradients(self) -> None:
        torch.nn.utils.clip_grad_value_(self.model.parameters(), self.grad_clip_value)

    def train_unit(self, epoch: int, pos: int) -> float | None:
        require_learning_allowed("un paso de entrenamiento del MASTER oficial")
        if self._order is None or self._order_epoch != int(epoch):
            self.begin_epoch(epoch)
        assert self._order is not None
        index = self.train_lo + int(self._order[pos])
        if int(self.ctx.source.get(index).valid.sum()) < MIN_VALID_ROWS:
            return None
        common.assert_no_autocast(self.device)
        batch = self.tensors(index)
        feature = batch["x"][batch["valid"]]  # official DropnaLabel
        label = batch["y"][batch["valid"]]
        if int(0.025 * label.shape[0]) > 0:  # the official slice is empty below 40 rows
            mask, label = self._official_base.drop_extreme(label)
            feature = feature[mask]
        if float(label.std()) < 1e-12:
            return None
        label = self._official_base.zscore(label)  # official CSZScoreNorm
        self.model.train()
        self._set_lr()
        pred = self.model(feature)
        loss = torch.mean((pred - label) ** 2)  # official loss_fn without missing labels
        value = float(loss.detach())
        if not math.isfinite(value):
            self.nonfinite_losses += 1
            if self.nonfinite_losses > 50:
                raise FloatingPointError("MASTER_Official: more than 50 non-finite losses")
            return None
        self.optimizer.zero_grad()
        loss.backward()
        self.clip_gradients()
        self.optimizer.step()
        self.steps += 1
        return value

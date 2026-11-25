"""PyTorch Lightning module for training the PICNNs of Section 3."""
from typing import Dict

import pytorch_lightning as pl
import torch

from .losses import LOSSES
from .metrics import image_metrics
from ..networks import PICNN


class PICNNModule(pl.LightningModule):
    """Unrolled network + physics-informed (or supervised MSE) loss.

    Args:
        stages: number K of unrolled stages.
        loss: dict with ``name`` (key of :data:`src.utils.losses.LOSSES`) and its parameters.
        lr: Adam learning rate.
        meta: information stored in the checkpoints (read back by ``test.py``).
    """

    def __init__(self, stages: int, loss: Dict, lr: float, meta: Dict):
        super().__init__()
        self.save_hyperparameters()
        self.model = PICNN(stages)
        loss = dict(loss)
        self.criterion = LOSSES[loss.pop("name")](**loss)
        self.lr = lr
        self.meta = {**meta, "stages": stages}

    def forward(self, u0):
        return self.model(u0)

    def training_step(self, batch, batch_idx):
        noisy, target, _ = batch
        loss = self.criterion(self.model(noisy), target)
        self.log("train/loss", loss, on_step=False, on_epoch=True, prog_bar=True, batch_size=noisy.shape[0])
        return loss

    def validation_step(self, batch, batch_idx):
        noisy, target, _ = batch
        out = self.model(noisy)
        self.log("val/loss", self.criterion(out, target), on_epoch=True, batch_size=1)
        for name, value in image_metrics(out["pred"], target["gt"]).items():
            self.log(f"val/{name}", value, on_epoch=True, batch_size=1, prog_bar=name == "psnr")

    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=self.lr)

    def on_save_checkpoint(self, checkpoint):
        checkpoint["meta"] = self.meta

"""Train a PICNN on CBSD68 with a physics-informed loss (Section 3.2, Table 2).

Examples:
    python src/train.py picnn=nlheat noise_sigma=10 data=/path/to/CBSD68
    python src/train.py picnn=tvflow noise_sigma=25 data=/path/to/CBSD68 accelerator=gpu
    python src/train.py picnn=baseline noise_sigma=10 data=/path/to/CBSD68   # supervised MSE
"""
import sys
from pathlib import Path

# Run as `python src/<script>.py` from the repository root: make `src` importable as a package
sys.path[0] = str(Path(__file__).resolve().parents[1])

import hydra
import pytorch_lightning as pl
from hydra.utils import to_absolute_path
from omegaconf import DictConfig, OmegaConf
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.loggers import TensorBoardLogger

from src.data import CBSD68DataModule
from src.utils.training import PICNNModule


@hydra.main(config_path="../configs", config_name="train", version_base="1.3")
def main(cfg: DictConfig):
    print(OmegaConf.to_yaml(cfg, resolve=True))
    pl.seed_everything(cfg.seed, workers=True)
    out_dir = Path(to_absolute_path(cfg.output_dir))

    p = cfg.picnn
    datamodule = CBSD68DataModule(
        path=to_absolute_path(cfg.data), sigma=cfg.noise_sigma, batch_size=cfg.batch_size,
        crop_size=cfg.crop_size, num_workers=cfg.num_workers, seed=cfg.seed,
        nl_weights=OmegaConf.to_container(p.weights, resolve=True) if p.loss.name == "nlheat" else None,
        weights_device=cfg.weights_device,
    )
    module = PICNNModule(
        stages=p.stages, loss=OmegaConf.to_container(p.loss, resolve=True), lr=cfg.lr,
        meta={"noise_sigma": cfg.noise_sigma, "loss": OmegaConf.to_container(p.loss, resolve=True),
              "weights": OmegaConf.to_container(p.weights, resolve=True) if p.loss.name == "nlheat" else None},
    )
    trainer = pl.Trainer(
        max_epochs=cfg.max_epochs, accelerator=cfg.accelerator, devices=cfg.devices,
        logger=TensorBoardLogger(str(out_dir), name="", version=""),
        callbacks=[ModelCheckpoint(dirpath=out_dir / "checkpoints", filename="best", monitor="val/psnr",
                                   mode="max", save_last=True, auto_insert_metric_name=False)],
    )
    trainer.fit(module, datamodule=datamodule)


if __name__ == "__main__":
    main()

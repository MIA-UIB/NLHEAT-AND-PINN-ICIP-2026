"""Datasets used in the paper.

IPOL (test, Tables 1 and 2): the 18 colour images of the NL-means IPOL article,
    A. Buades, B. Coll, J.-M. Morel, "Non-Local Means Denoising",
    Image Processing On Line, 1 (2011), https://doi.org/10.5201/ipol.2011.bcm_nlm
shipped in ``data/IPOLmini``.

CBSD68 (training, Table 2): colour version of the 68 test images of the Berkeley
Segmentation Dataset (Martin et al., ICCV 2001), split 80% / 20% into training and
validation sets. Training uses non-overlapping 128 x 128 crops; validation uses full images.
"""
from typing import Optional

import pytorch_lightning as pl
import torch
from torch.utils.data import DataLoader

from ..operators.weights import NLMeansWeights
from .common import NoisyImages, WithNLWeights, list_images


def ipol_dataset(path: str, sigma: float, seed: int = 42) -> NoisyImages:
    return NoisyImages(list_images(path), sigma, seed)


def cbsd68_split(files, n_val: int = 14, seed: int = 0):
    """Fixed random split of the sorted CBSD68 file list (54 train / 14 validation)."""
    perm = torch.randperm(len(files), generator=torch.Generator().manual_seed(seed)).tolist()
    return [files[i] for i in perm[n_val:]], [files[i] for i in perm[:n_val]]


class CBSD68DataModule(pl.LightningDataModule):
    """Noisy CBSD68 crops for training the PICNNs.

    Args:
        path: folder with the 68 CBSD68 images (``0000.png`` ... ``0067.png``).
        sigma: noise standard deviation (8-bit scale).
        nl_weights: kwargs of :class:`NLMeansWeights` when the loss needs the nonlocal
            weights (NL-heat loss), otherwise ``None``.
    """

    def __init__(self, path: str, sigma: float, batch_size: int = 16, crop_size: int = 128,
                 num_workers: int = 4, seed: int = 42, nl_weights: Optional[dict] = None,
                 weights_device: str = "cpu"):
        super().__init__()
        self.path, self.sigma, self.seed = path, sigma, seed
        self.batch_size, self.crop_size, self.num_workers = batch_size, crop_size, num_workers
        self.nl_weights, self.weights_device = nl_weights, weights_device
        self.train_set = self.val_set = None

    def setup(self, stage=None):
        if self.train_set is not None:
            return
        train_files, val_files = cbsd68_split(list_images(self.path))
        train = NoisyImages(train_files, self.sigma, self.seed, crop_size=self.crop_size)
        val = NoisyImages(val_files, self.sigma, self.seed + 1)
        if self.nl_weights is not None:
            w = NLMeansWeights(**self.nl_weights)
            train = WithNLWeights(train, w, self.weights_device)
            val = WithNLWeights(val, w, self.weights_device)
        self.train_set, self.val_set = train, val

    def train_dataloader(self):
        return DataLoader(self.train_set, batch_size=self.batch_size, shuffle=True,
                          num_workers=self.num_workers, persistent_workers=self.num_workers > 0)

    def val_dataloader(self):
        return DataLoader(self.val_set, batch_size=1, shuffle=False,
                          num_workers=self.num_workers, persistent_workers=self.num_workers > 0)

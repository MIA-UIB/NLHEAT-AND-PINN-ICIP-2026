"""Shared data utilities: image loading, additive white Gaussian noise (AWGN) and
precomputation of the nonlocal weights for the physics-informed training."""
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms.functional import to_tensor
from tqdm import tqdm

from ..operators.weights import NLMeansWeights

IMG_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}


def list_images(folder) -> List[Path]:
    folder = Path(folder)
    if not folder.is_dir():
        raise FileNotFoundError(f"Image folder not found: {folder}")
    files = sorted(p for p in folder.iterdir() if p.suffix.lower() in IMG_EXTENSIONS)
    if not files:
        raise FileNotFoundError(f"No images found in {folder}")
    return files


def load_rgb(path) -> torch.Tensor:
    """RGB image as a [3, H, W] float tensor in [0, 1]."""
    return to_tensor(Image.open(path).convert("RGB"))


def add_gaussian_noise(img: torch.Tensor, sigma: float, generator: torch.Generator) -> torch.Tensor:
    """u_0 = clip(u + n, 0, 1), n ~ N(0, (sigma/255)^2) i.i.d. per pixel and channel."""
    noise = torch.randn(img.shape, generator=generator, dtype=img.dtype)
    return torch.clamp(img + noise * (sigma / 255.0), 0.0, 1.0)


def crop_grid(img: torch.Tensor, size: int) -> List[torch.Tensor]:
    """Non-overlapping size x size crops covering the image from its top-left corner."""
    _, H, W = img.shape
    return [img[:, i * size:(i + 1) * size, j * size:(j + 1) * size]
            for i in range(H // size) for j in range(W // size)]


class NoisyImages(Dataset):
    """Clean/noisy pairs. The noise is drawn once, in order, from a generator seeded with
    ``seed``, so the noisy images are identical across runs and machines.

    Items are ``(u_0, {"gt": u}, name)``.
    """

    def __init__(self, files: Sequence[Path], sigma: float, seed: int = 42, crop_size: Optional[int] = None):
        g = torch.Generator().manual_seed(seed)
        self.gt, self.noisy, self.names = [], [], []
        for f in files:
            img = load_rgb(f)
            parts = crop_grid(img, crop_size) if crop_size else [img]
            for k, part in enumerate(parts):
                self.gt.append(part)
                self.noisy.append(add_gaussian_noise(part, sigma, g))
                self.names.append(f.stem if not crop_size else f"{f.stem}_{k}")

    def __len__(self):
        return len(self.gt)

    def __getitem__(self, i):
        return self.noisy[i], {"gt": self.gt[i]}, self.names[i]


class WithNLWeights(Dataset):
    """Adds the NL-means weights (omega(x, y), omega(y, x)) of each noisy image to the
    target dict, as needed by :class:`src.losses.NLHeatLoss`. Weights are computed
    once (they are image dependent but fixed during training) and kept on the CPU.

    Memory: 2 * H * W * q^2 floats per image.
    """

    def __init__(self, base: Dataset, weights: NLMeansWeights, device: str = "cpu"):
        self.base = base
        weights = weights.to(device)
        self.weights: List[Tuple[torch.Tensor, torch.Tensor]] = []
        for i in tqdm(range(len(base)), desc="NL-means weights"):
            noisy = base[i][0].unsqueeze(0).to(device)
            wxy, wyx = weights(noisy)
            self.weights.append((wxy[0].cpu(), wyx[0].cpu()))

    def __len__(self):
        return len(self.base)

    def __getitem__(self, i):
        noisy, target, name = self.base[i]
        return noisy, {**target, "weights": self.weights[i]}, name

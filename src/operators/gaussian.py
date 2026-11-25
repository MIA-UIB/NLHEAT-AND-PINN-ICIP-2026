"""Depthwise Gaussian smoothing G_sigma * u.

Used (i) to compute the NL-means weights on the low-pass filtered observation
(u_0)_sigma = G_sigma * u_0 (Section 2.1, below Eq. (3)) and (ii) inside the
Catte et al. regularised Perona-Malik model.

Third-party code
----------------
Adapted from the ``GaussianSmoothing`` module posted by Adrian Sahlman
(user "tetratrio") on the PyTorch forums, 1 December 2018:
https://discuss.pytorch.org/t/is-there-anyway-to-do-gaussian-filtering-for-an-image-2d-3d-in-pytorch/12351/8
Changes: restricted to 2-D, replicate padding ('same' output size), kernel
stored as a non-trainable buffer.
"""
import math
import numbers

import torch
from torch import nn


def gaussian_kernel_size(sigma: float) -> int:
    """Odd kernel size covering the support of G_sigma (as used in all experiments)."""
    return 4 * math.ceil(sigma + 1) + 1


class GaussianSmoothing(nn.Module):
    """Apply a 2-D Gaussian filter separately to each channel of a [B, C, H, W] tensor.

    Args:
        channels: number of image channels C.
        kernel_size: size of the (square) Gaussian kernel.
        sigma: standard deviation of the Gaussian kernel.
    """

    def __init__(self, channels: int, kernel_size: int, sigma: float):
        super().__init__()
        if isinstance(kernel_size, numbers.Number):
            kernel_size = [kernel_size] * 2
        if isinstance(sigma, numbers.Number):
            sigma = [sigma] * 2

        # The 2-D Gaussian kernel is the product of two 1-D Gaussians.
        kernel = 1
        meshgrids = torch.meshgrid(
            [torch.arange(size, dtype=torch.float32) for size in kernel_size], indexing="ij"
        )
        for size, std, mgrid in zip(kernel_size, sigma, meshgrids):
            mean = (size - 1) / 2
            kernel = kernel * torch.exp(-(((mgrid - mean) / std) ** 2) / 2) / (std * math.sqrt(2 * math.pi))
        kernel = kernel / torch.sum(kernel)  # unit mass

        # Depthwise convolution weight [C, 1, k, k]
        kernel = kernel.view(1, 1, *kernel.size()).repeat(channels, 1, 1, 1)
        self.register_buffer("weight", kernel)
        self.conv = nn.Conv2d(channels, channels, kernel_size=kernel_size, groups=channels,
                              padding="same", bias=False, padding_mode="replicate")
        self.conv.weight.data = kernel
        self.conv.weight.requires_grad = False

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        self.conv.weight.data = self.weight.to(u.device)
        return self.conv(u)

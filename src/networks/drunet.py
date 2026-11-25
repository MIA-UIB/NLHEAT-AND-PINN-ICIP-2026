"""Lightweight Deep Residual UNet used as the stage network of the PICNN (Section 3.1).

Two-scale residual UNet with residual blocks in both the encoder and decoder paths:

    head (3x3 conv, 3->64)
    down1: 2 x ResBlock(64)  + 2x2 stride-2 conv (64->128)
    body : 2 x ResBlock(128)                                 (+ skip)
    up1  : 2x2 stride-2 transposed conv (128->64) + 2 x ResBlock(64)   (+ skip)
    tail (3x3 conv, 64->3)

All convolutions are bias-free.

Third-party code
----------------
Adapted from ``UNetRes`` (DRUNet) of the KAIR toolbox by Kai Zhang,
https://github.com/cszn/KAIR (models/network_unet.py), released under the MIT License,
Copyright (c) 2019 Kai Zhang:

    K. Zhang, Y. Li, W. Zuo, L. Zhang, L. Van Gool, R. Timofte,
    "Plug-and-Play Image Restoration with Deep Denoiser Prior", IEEE TPAMI, 2021.

Changes: 2 scales and 2 residual blocks per level instead of 4 and 4, no noise-level
input map, a ReLU after each residual sum, odd image sizes handled by padding.
See also M. Jafari et al., "DRU-Net: an efficient deep convolutional neural network for
medical image segmentation", IEEE ISBI 2020 (cited in the paper).
"""
import torch
from torch import nn


class ResidualBlock(nn.Module):
    """x -> ReLU(x + conv(ReLU(conv(x))))."""

    def __init__(self, channels: int):
        super().__init__()
        self.res = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=1, bias=False),
            nn.ReLU(),
            nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=1, bias=False),
        )
        self.relu = nn.ReLU()

    def forward(self, x):
        return self.relu(x + self.res(x))


class LightDRUNet(nn.Module):
    def __init__(self, in_channels: int = 3, out_channels: int = 3, features: int = 64):
        super().__init__()
        f = features
        self.head = nn.Conv2d(in_channels, f, kernel_size=3, stride=1, padding=1, bias=False)
        self.down1 = nn.Sequential(ResidualBlock(f), ResidualBlock(f),
                                   nn.Conv2d(f, 2 * f, kernel_size=2, stride=2, padding=0, bias=False))
        self.body = nn.Sequential(ResidualBlock(2 * f), ResidualBlock(2 * f))
        self.up1 = nn.Sequential(nn.ConvTranspose2d(2 * f, f, kernel_size=2, stride=2, padding=0, bias=False),
                                 ResidualBlock(f), ResidualBlock(f))
        self.tail = nn.Conv2d(f, out_channels, kernel_size=3, stride=1, padding=1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        H, W = x.shape[-2:]
        x = nn.functional.pad(x, (0, W % 2, 0, H % 2))   # even size for the 2x down/up-sampling
        x1 = self.head(x)
        x2 = self.down1(x1)
        x2 = self.body(x2) + x2
        x1 = self.up1(x2) + x1
        return self.tail(x1)[..., :H, :W]

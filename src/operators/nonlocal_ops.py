"""Discrete nonlocal operators (Section 2.2).

The weights omega_ij are only non-zero inside a q x q search window N_i centred at x_i,
so a weight field is stored as a tensor ``w`` of shape [B, H, W, 1, q^2], where
``w[b, i, j, 0, k]`` is the weight between pixel x = (i, j) and its k-th neighbour
y = x + d_k, with the offsets d_k enumerated in row-major order over the window.

``unfold_window`` gathers, for every pixel, the values u(y) for y in N_x using the
zero-padded extended domain Omega_d~ (padding floor(q/2)); out-of-image neighbours
always carry a zero weight, which implements the nonlocal homogeneous Neumann
condition varpi(x, y) = 0 for x in Omega, y in Gamma.
"""
import math

import torch
import torch.nn.functional as F


def window_size_of(w: torch.Tensor) -> int:
    """Recover q from a weight tensor [..., q^2]."""
    q = int(round(math.sqrt(w.shape[-1])))
    assert q * q == w.shape[-1], "last dimension of the weights must be q^2"
    return q


def unfold_window(u: torch.Tensor, window_size: int) -> torch.Tensor:
    """[B, C, H, W] -> [B, H, W, q^2, C] with the values u(y), y in N_x (zero outside Omega)."""
    b, c, h, w = u.shape
    u_unf = F.unfold(u, window_size, padding=window_size // 2)            # [B, C*q^2, H*W]
    u_unf = u_unf.view(b, c, window_size * window_size, h, w)
    return u_unf.permute(0, 3, 4, 2, 1)


def weighted_sum(w: torch.Tensor, u_unf: torch.Tensor) -> torch.Tensor:
    """sum_{j in N_i} w_ij u_j for every pixel i.

    Args:
        w: weights [B, H, W, 1, q^2].
        u_unf: output of :func:`unfold_window`, [B, H, W, q^2, C].
    Returns:
        [B, C, H, W]
    """
    return torch.matmul(w, u_unf).permute(0, 4, 1, 2, 3)[..., 0]


def weight_sum(w: torch.Tensor) -> torch.Tensor:
    """sum_{j in N_i} w_ij for every pixel i, shape [B, 1, H, W]."""
    return w.sum(dim=-1).permute(0, 3, 1, 2)

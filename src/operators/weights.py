"""NL-means weighting function, Eq. (3):

    omega(x, y) = 1/C(x) * exp( -||P_x - P_y||_2^2 / h^2 ),

where P_x, P_y are p x p patches centred at x and y, h > 0 controls the decay with
patch dissimilarity and C(x) normalises the weights so that sum_y omega(x, y) = 1.
Following Section 2.1, the weights can be computed on the low-pass filtered observation
(u_0)_sigma = G_sigma * u_0 (``filter_sigma``); with ``filter_sigma=None`` the plain
NL-means weights of Buades et al. are obtained (used by the NL-means baseline).

Implementation details (identical to the code used for the paper):
  * weights are restricted to a q x q search window N_x (Section 2.2);
  * patches are built on the image reflect-padded by floor(p/2);
  * neighbours y outside the image domain get omega(x, y) = 0 (nonlocal Neumann BC);
  * the self-weight omega(x, x) is replaced by the largest weight in the window, the
    usual NL-means convention (Buades, Coll & Morel, IPOL 2011), which guarantees
    omega(x, x) > 0 as required by Theorem 1;
  * the transposed weights omega(y, x), needed for varpi = omega(x,y) + omega(y,x)
    since omega is not symmetric, are returned in the same [B, H, W, 1, q^2] layout.

Instead of materialising the [H, W, C, p^2, q^2] patch tensor (several GB for a
384 x 256 image and q = 21), the patch distances are accumulated one offset d at a time
with a p x p box filter, so memory is O(q^2 H W) for the output only.
"""
from typing import Optional, Tuple

import torch
import torch.nn.functional as F
from torch import nn

from .gaussian import GaussianSmoothing, gaussian_kernel_size


def window_offsets(window_size: int):
    """Row-major offsets d_k = (di, dj) of the q x q window, k = 0, ..., q^2 - 1."""
    r = window_size // 2
    return [(k // window_size - r, k % window_size - r) for k in range(window_size ** 2)]


def transpose_weights(w: torch.Tensor, window_size: int) -> torch.Tensor:
    """Given w[x, k] = omega(x, x + d_k), return wt[x, k] = omega(x + d_k, x).

    Since d_{q^2-1-k} = -d_k, omega(x + d_k, x) = w[x + d_k, q^2 - 1 - k]. Entries whose
    neighbour x + d_k falls outside the image are set to zero.
    """
    B, H, W, _, K = w.shape
    r = window_size // 2
    w_pad = F.pad(w, (0, 0, 0, 0, r, r, r, r))           # zero-pad the H and W dims
    wt = torch.zeros_like(w)
    for k, (di, dj) in enumerate(window_offsets(window_size)):
        wt[..., k] = w_pad[:, r + di: r + di + H, r + dj: r + dj + W, :, K - 1 - k]
    return wt


class NLMeansWeights(nn.Module):
    """Compute (omega(x, y), omega(y, x)) for every x and every y in its q x q window.

    Args:
        patch_size: p, side of the comparison patches (3 in the paper).
        window_size: q, side of the search window N_x (odd).
        h: filtering parameter of Eq. (3) (images in [0, 1]).
        filter_sigma: std of the Gaussian pre-filter G_sigma; ``None`` disables it.
    """

    def __init__(self, patch_size: int, window_size: int, h: float, filter_sigma: Optional[float] = None):
        super().__init__()
        assert window_size % 2 == 1 and patch_size % 2 == 1
        self.patch_size = patch_size
        self.window_size = window_size
        self.h = h
        self.filter_sigma = filter_sigma
        self.prefilter = (GaussianSmoothing(3, gaussian_kernel_size(filter_sigma), filter_sigma)
                          if filter_sigma else None)

    @torch.no_grad()
    def forward(self, u0: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """u0: [B, C, H, W] in [0, 1]. Returns wxy, wyx of shape [B, H, W, 1, q^2]."""
        if self.prefilter is not None:
            u0 = self.prefilter(u0)
        B, C, H, W = u0.shape
        q, p = self.window_size, self.patch_size
        r, s = q // 2, p // 2
        K = q * q

        # Image extended by reflection for the patches, then by zeros for the window shifts.
        u_r = F.pad(u0, (s, s, s, s), mode="reflect")
        u_rz = F.pad(u_r, (r, r, r, r))
        box = torch.ones(1, 1, p, p, device=u0.device, dtype=u0.dtype)

        # Squared patch distances ||P_x - P_{x+d}||^2 / h^2, one offset d at a time.
        dist = torch.empty(B, H, W, 1, K, device=u0.device, dtype=u0.dtype)
        Hr, Wr = u_r.shape[-2:]
        for k, (di, dj) in enumerate(window_offsets(q)):
            shifted = u_rz[..., r + di: r + di + Hr, r + dj: r + dj + Wr]
            sq = ((u_r - shifted) ** 2).sum(dim=1, keepdim=True)     # [B, 1, Hr, Wr]
            dist[..., 0, k] = F.conv2d(sq, box)[:, 0] / self.h ** 2  # sum over the p x p patch
        expw = torch.exp(-dist)

        # Zero weight for neighbours outside Omega (nonlocal homogeneous Neumann BC).
        inside = F.unfold(F.pad(torch.ones(1, 1, H, W, device=u0.device, dtype=u0.dtype), (r, r, r, r)), q)
        inside = inside.view(1, K, H, W).permute(0, 2, 3, 1).unsqueeze(3)   # [1, H, W, 1, K]
        expw = expw * inside

        # Self-weight omega(x, x) := max_{y != x} omega(x, y).
        centre = K // 2
        others = torch.arange(K, device=u0.device) != centre
        expw[..., centre] = expw[..., others].max(dim=-1).values

        # Normalisation 1 / C(x).
        wxy = expw / expw.sum(dim=-1, keepdim=True)
        wyx = transpose_weights(wxy, q) * inside
        return wxy, wyx

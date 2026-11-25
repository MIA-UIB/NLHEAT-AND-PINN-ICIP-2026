"""Nonlocal models of Table 1: the proposed nonlocal heat equation and two baselines.

Proposed model (Section 2.1, Eq. (2)): the nonlocal Neumann problem

    u_t(t, x) = int_Omega varpi(x, y) (u(t, y) - u(t, x)) dy,   u(0, x) = u_0(x),

with varpi(x, y) = omega(x, y) + omega(y, x) and omega the (non-symmetric) NL-means
weights of Eq. (3). It is solved with the unconditionally stable semi-implicit
scheme (5):

    (u_i^{n+1} - u_i^n) / dt = sum_{j in N_i} varpi_ij (u_j^n - u_i^{n+1})
    <=>  u_i^{n+1} = (u_i^n + dt sum_j varpi_ij u_j^n) / (1 + dt sum_j varpi_ij).

Baselines: the NL-means filter (Buades, Coll & Morel, 2005) and the fractional heat
equation u_t = -(-Delta)^s u (Gatto & Hesthaven, 2015).
"""
import torch
import torch.nn.functional as F
from torchmetrics.functional.image import peak_signal_noise_ratio as psnr_fn

from ..operators.nonlocal_ops import unfold_window, weight_sum, weighted_sum, window_size_of
from .base import PDESolver


class NLHeat(PDESolver):
    """Proposed nonlocal heat equation (2), semi-implicit scheme (5)."""

    needs_weights = True
    reset_patience = True

    def __init__(self, dt: float, **kw):
        super().__init__(**kw)
        self.dt = dt

    def prepare(self, u0, wxy=None, wyx=None):
        assert wxy is not None and wyx is not None, "NLHeat needs the weights (omega(x,y), omega(y,x))"
        self.wxy, self.wyx = wxy, wyx
        self.q = window_size_of(wxy)
        # sum_j varpi_ij does not depend on u: precompute 1 + dt * sum_j varpi_ij
        self.denominator = 1 + self.dt * (weight_sum(wxy) + weight_sum(wyx))

    def step(self, u):
        u_unf = unfold_window(u, self.q)
        varpi_u = weighted_sum(self.wxy, u_unf) + weighted_sum(self.wyx, u_unf)   # sum_j varpi_ij u_j
        return (u + self.dt * varpi_u) / self.denominator


class NLMeans(torch.nn.Module):
    """NL-means filter  NL(u)(x) = sum_y omega(x, y) u(y)  (one-shot, no time evolution)."""

    needs_weights = True

    def __init__(self, **kw):
        super().__init__()

    @torch.no_grad()
    def forward(self, u0, gt=None, wxy=None, wyx=None):
        u_unf = unfold_window(u0, window_size_of(wxy))
        u = (weighted_sum(wxy, u_unf) / weighted_sum(wxy, torch.ones_like(u_unf))).clamp(0, 1)
        out = {"pred": u, "list": [(0, u0.clamp(0, 1)), (1, u)]}
        if gt is not None:
            out.update(psnr=psnr_fn(u, gt, data_range=1.0).item(), psnr_iter=1)
        return out


class FractionalHeat(PDESolver):
    """Fractional heat equation u_t = -alpha (-Delta)^s u, finite-difference discretisation.

    The fractional Laplacian is approximated by the truncated singular kernel
    w(z) = |z|^{-2-2s} on a (2R+1) x (2R+1) stencil (R = ``radius``), solved with the
    semi-implicit scheme

        u^{n+1} = (u^n + alpha dt (w * u^n)) / (1 + alpha dt sum_z w(z)),

    with reflecting (Neumann) boundary conditions. Unlike omega in Eq. (3), these
    weights only depend on spatial distances.

    Note: the iterate reported as the solution at step n is u^{n-1} (``lagged_output``),
    as in the code that produced Table 1.
    """

    reset_patience = True
    lagged_output = True

    def __init__(self, dt: float, s: float, radius: int, alpha: float = 1.0, **kw):
        super().__init__(**kw)
        assert 0 < s < 1
        self.dt, self.s, self.radius, self.alpha = dt, s, radius, alpha

    def prepare(self, u0, wxy=None, wyx=None):
        R = self.radius
        y, x = torch.meshgrid(torch.arange(-R, R + 1, device=u0.device),
                              torch.arange(-R, R + 1, device=u0.device), indexing="ij")
        dist = torch.sqrt(x.float() ** 2 + y.float() ** 2)
        dist[R, R] = 1.0
        w = dist ** (-2 - 2 * self.s)
        w[R, R] = 0.0
        self.kernel = w.view(1, 1, 2 * R + 1, 2 * R + 1)
        self.denominator = 1 + self.alpha * self.dt * w.sum()

    def step(self, u):
        B, C, H, W = u.shape
        R = self.radius
        u_pad = F.pad(u, (R, R, R, R), mode="reflect")
        conv = F.conv2d(u_pad.view(B * C, 1, H + 2 * R, W + 2 * R), self.kernel).view(B, C, H, W)
        return (u + self.alpha * self.dt * conv) / self.denominator

"""Local diffusion models of Eq. (1) used as baselines in Table 1.

Heat equation      u_t = alpha * Delta u                       (Koenderink, 1984)
TV flow            u_t = alpha * div( grad u / |grad u| )        (Rudin, Osher & Fatemi, 1992)
Perona-Malik       u_t = div( g(|grad u|) grad u )               (Perona & Malik, 1990)
Catte et al.       u_t = div( g(|grad G_s * u|) grad u )         (Catte, Lions, Morel & Coll, 1992)
You-Kaveh          u_t = -Delta( g(|grad u|) Delta u )           (You & Kaveh, 2000)

with the edge-stopping function g(s) = 1 / (1 + (s/K)^2) ("inverse") or
g(s) = exp(-(s/K)^2) ("exponential"). K is given in 8-bit grey levels (images are in
[0, 1], so K/255 is used). Neumann boundary conditions d_nu u = 0 are imposed by
reflect padding. Note that, as in the experiments, the You-Kaveh diffusivity is
evaluated on |grad u|.
"""
import torch
import torch.nn.functional as F

from ..operators.gaussian import GaussianSmoothing, gaussian_kernel_size
from ..operators.local import divergence, grad, grad_norm, laplacian
from .base import PDESolver


def edge_stopping(kind: str, K: float):
    if kind == "inverse":
        return lambda s: 1 / (1 + (s / K) ** 2)
    if kind == "exponential":
        return lambda s: torch.exp(-((s / K) ** 2))
    raise ValueError(f"Unknown edge-stopping function '{kind}'")


class Heat(PDESolver):
    """Heat equation, semi-implicit 5-point scheme (implicit in the centre pixel):

        u_i^{n+1} = (u_i^n + alpha dt sum_{j ~ i} u_j^n) / (1 + 4 alpha dt).
    """

    def __init__(self, dt: float, alpha: float = 1.0, **kw):
        super().__init__(**kw)
        self.dt, self.alpha = dt, alpha

    def step(self, u):
        up = F.pad(u, (1, 1, 1, 1), mode="reflect")
        coeff = self.alpha * self.dt / (1 + 4 * self.alpha * self.dt)
        return coeff * (u / (self.dt * self.alpha)
                        + up[:, :, 2:, 1:-1] + up[:, :, :-2, 1:-1] + up[:, :, 1:-1, 2:] + up[:, :, 1:-1, :-2])


class TVFlow(PDESolver):
    """TV flow, explicit scheme  u^{n+1} = u^n + alpha dt div(grad u^n / (|grad u^n| + eps))."""

    def __init__(self, dt: float, alpha: float = 1.0, eps: float = 1e-4, **kw):
        super().__init__(**kw)
        self.dt, self.alpha, self.eps = dt, alpha, eps

    def step(self, u):
        up = F.pad(u, (1, 1, 1, 1), mode="reflect")
        ux, uy = grad(up)
        norm = grad_norm(ux, uy) + self.eps
        return (up + self.dt * self.alpha * divergence(ux / norm, uy / norm))[:, :, 1:-1, 1:-1]


class PeronaMalik(PDESolver):
    """Perona-Malik equation, explicit scheme  u^{n+1} = u^n + dt div(g(|grad u_s^n|) grad u^n),

    where u_s = u (Perona-Malik) or u_s = G_sigma * u (Catte et al., ``sigma`` > 0).
    """

    strict = False

    def __init__(self, dt: float, K: float, detector_function: str = "inverse", sigma: float = 0.0, **kw):
        super().__init__(**kw)
        self.dt = dt
        self.g = edge_stopping(detector_function, K / 255)
        self.smooth = GaussianSmoothing(3, gaussian_kernel_size(sigma), sigma) if sigma else None

    def step(self, u):
        us = self.smooth(u) if self.smooth is not None else u
        up = F.pad(u, (1, 1, 1, 1), mode="reflect")
        ux, uy = grad(up)
        sx, sy = grad(F.pad(us, (1, 1, 1, 1), mode="reflect"))
        g = self.g(grad_norm(sx, sy))
        return (up + self.dt * divergence(g * ux, g * uy))[:, :, 1:-1, 1:-1]


class CatteEtAl(PeronaMalik):
    """Regularised Perona-Malik model of Catte et al. (diffusivity on G_sigma * u)."""

    def __init__(self, sigma: float = 1.0, **kw):
        super().__init__(sigma=sigma, **kw)


class YouKaveh(PDESolver):
    """You-Kaveh fourth-order model, explicit scheme  u^{n+1} = u^n - dt Delta(g Delta u^n)."""

    strict = False

    def __init__(self, dt: float, K: float, detector_function: str = "inverse", **kw):
        super().__init__(**kw)
        self.dt = dt
        self.g = edge_stopping(detector_function, K / 255)

    def step(self, u):
        g = self.g(grad_norm(*grad(u)))
        return u - self.dt * laplacian(g * laplacian(u))

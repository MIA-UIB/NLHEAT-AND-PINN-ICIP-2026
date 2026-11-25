"""Physics-informed losses of Section 3 (Table 2) and the supervised baseline.

Given the PICNN states {u^n}_{n=0}^K (u^0 = u_0), a PINN penalises the residual
r_theta = d_t u_theta - N(u_theta) of the governing equation. Each loss below
discretises d_t with the explicit Euler step of size ``tau`` (= Delta t) and averages
the mean squared residual over the K stages:

    L = 1/K sum_{n=0}^{K-1} || (u^{n+1} - u^n) / tau - N(u^n) ||^2.

Only the noisy image u_0 is used (no ground truth): the losses are unsupervised.
The boundary condition is encoded in the discretisation of N.

All losses take ``output`` = {"pred", "img_list"} from :class:`src.networks.PICNN`
and ``target`` = {"gt", ["weights"]} from the data loaders.
"""
import torch
import torch.nn.functional as F
from torch import nn

from ..operators.local import divergence, grad, grad_norm, laplacian
from ..operators.nonlocal_ops import unfold_window, weight_sum, weighted_sum, window_size_of


class NLHeatLoss(nn.Module):
    """Proposed nonlocal physics-informed loss, Eq. (6), built on the explicit scheme (4):

        (u_i^{n+1} - u_i^n) / tau = sum_{j in N_i} varpi_ij (u_j^n - u_i^n).

    The residual is implemented multiplied by tau,

        u^{n+1} - u^n (1 - tau sum_j varpi_ij) - tau sum_j varpi_ij u_j^n,

    i.e. Eq. (6) up to the constant factor tau^2. The weights omega(x, y), omega(y, x)
    of Eq. (3) are precomputed on each noisy training image and passed in
    ``target["weights"]``.
    """

    def __init__(self, tau: float):
        super().__init__()
        self.tau = tau

    def forward(self, output, target):
        states = output["img_list"]
        wxy, wyx = target["weights"]
        q = window_size_of(wxy)
        varpi_sum = weight_sum(wxy) + weight_sum(wyx)            # sum_j varpi_ij, [B, 1, H, W]
        loss = 0.0
        for u, u_next in zip(states[:-1], states[1:]):
            u_unf = unfold_window(u, q)
            varpi_u = weighted_sum(wxy, u_unf) + weighted_sum(wyx, u_unf)
            residual = u_next - u * (1 - self.tau * varpi_sum) - self.tau * varpi_u
            loss = loss + (residual ** 2).mean()
        return loss / (len(states) - 1)


class HeatLoss(nn.Module):
    """Heat equation u_t = alpha Delta u."""

    def __init__(self, tau: float, alpha: float = 1.0):
        super().__init__()
        self.tau, self.alpha = tau, alpha

    def forward(self, output, target):
        states = output["img_list"]
        loss = 0.0
        for u, u_next in zip(states[:-1], states[1:]):
            residual = (u_next - u) / self.tau - self.alpha * laplacian(u)
            loss = loss + (residual ** 2).mean()
        return loss / (len(states) - 1)


class _GradientFlowLoss(nn.Module):
    """Residual (u^{n+1} - u^n)/tau - div(F(grad u^n)) with reflect (Neumann) padding."""

    def __init__(self, tau: float):
        super().__init__()
        self.tau = tau

    def operator(self, u):
        raise NotImplementedError

    def forward(self, output, target):
        states = [F.pad(u, (1, 1, 1, 1), mode="reflect") for u in output["img_list"]]
        loss = 0.0
        for u, u_next in zip(states[:-1], states[1:]):
            residual = ((u_next - u) / self.tau - self.operator(u))[:, :, 1:-1, 1:-1]
            loss = loss + (residual ** 2).mean()
        return loss / (len(states) - 1)


class TVFlowLoss(_GradientFlowLoss):
    """TV flow u_t = alpha div(grad u / |grad u|)."""

    def __init__(self, tau: float, alpha: float = 1.0, eps: float = 1e-4):
        super().__init__(tau)
        self.alpha, self.eps = alpha, eps

    def operator(self, u):
        ux, uy = grad(u)
        norm = grad_norm(ux, uy) + self.eps
        return self.alpha * divergence(ux / norm, uy / norm)


class PeronaMalikLoss(_GradientFlowLoss):
    """Perona-Malik u_t = div(g(|grad u|) grad u), g(s) = 1 / (1 + (s/K)^2).

    Here K is expressed in [0, 1] intensity units (not divided by 255).
    """

    def __init__(self, tau: float, K: float):
        super().__init__(tau)
        self.K = K

    def operator(self, u):
        ux, uy = grad(u)
        g = 1 / (1 + (grad_norm(ux, uy) / self.K) ** 2)
        return divergence(g * ux, g * uy)


class MSELoss(nn.Module):
    """Supervised baseline: ||u^K - u_gt||^2 (upper-bound reference in Table 2)."""

    def forward(self, output, target):
        return F.mse_loss(output["pred"], target["gt"])


LOSSES = {
    "nlheat": NLHeatLoss,
    "heat": HeatLoss,
    "tvflow": TVFlowLoss,
    "perona_malik": PeronaMalikLoss,
    "mse": MSELoss,
}

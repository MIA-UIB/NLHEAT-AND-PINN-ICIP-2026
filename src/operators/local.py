"""Finite-difference operators for the local PDE models (grid spacing Delta x = Delta y = 1).

All functions act on [B, C, H, W] tensors. The gradient uses forward differences and
the divergence is its negative adjoint (backward differences), which is the standard
discretisation for the second-order models of Eq. (1) (heat, TV flow, Perona-Malik).
Homogeneous Neumann boundary conditions (d_nu u = 0) are imposed by the callers by
reflect-padding the image.
"""
import torch
import torch.nn.functional as F


def grad(u: torch.Tensor):
    """Forward-difference gradient (u_x, u_y), set to zero on the last column / row."""
    dx = torch.zeros_like(u)
    dy = torch.zeros_like(u)
    dx[..., :, :-1] = u[..., :, 1:] - u[..., :, :-1]
    dy[..., :-1, :] = u[..., 1:, :] - u[..., :-1, :]
    return dx, dy


def divergence(vx: torch.Tensor, vy: torch.Tensor) -> torch.Tensor:
    """Backward-difference divergence, i.e. div = -grad^T."""
    dvx = torch.zeros_like(vx)
    dvy = torch.zeros_like(vy)
    dvx[..., :, 1:-1] = vx[..., :, 1:-1] - vx[..., :, :-2]
    dvy[..., 1:-1, :] = vy[..., 1:-1, :] - vy[..., :-2, :]
    dvx[..., :, 0] = vx[..., :, 0]
    dvx[..., :, -1] = -vx[..., :, -2]
    dvy[..., 0, :] = vy[..., 0, :]
    dvy[..., -1, :] = -vy[..., -2, :]
    return dvx + dvy


def grad_norm(dx: torch.Tensor, dy: torch.Tensor) -> torch.Tensor:
    """Colour gradient magnitude |grad u| = sqrt(sum_c (u_x^2 + u_y^2)), shape [B, 1, H, W]."""
    return torch.sqrt(torch.sum(dx ** 2 + dy ** 2, dim=1, keepdim=True))


def laplacian(u: torch.Tensor) -> torch.Tensor:
    """Five-point Laplacian with reflecting (Neumann) boundary conditions."""
    up = F.pad(u, (1, 1, 1, 1), mode="reflect")
    return up[:, :, 2:, 1:-1] + up[:, :, :-2, 1:-1] + up[:, :, 1:-1, 2:] + up[:, :, 1:-1, :-2] - 4 * u

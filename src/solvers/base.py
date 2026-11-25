"""Common time-marching loop for the PDE-based denoisers of Table 1.

Every model of the form (1),  u_t = N(u),  u(0) = u_0,  is advanced with a one-step
scheme u^{n+1} = Phi(u^n) (implemented by :meth:`PDESolver.step`). As in the paper,
"all PDE-based methods were optimized in terms of PSNR": when the ground truth is
available, the iterate with the highest PSNR is returned (oracle stopping time) and the
evolution is stopped once the PSNR has not improved for ``patience`` iterations.
Without ground truth the solver simply runs ``max_steps`` iterations.

Two flags reproduce small differences between the original per-model implementations,
so that the numbers of Table 1 are reproduced exactly:
  * ``reset_patience``: whether the patience counter is reset when the PSNR improves
    (non-local solvers) or counts all non-improving iterations (local solvers);
  * ``strict``: whether an equal PSNR counts as an improvement.
"""
from typing import Dict, Optional, Sequence

import torch
from torch import nn
from torchmetrics.functional.image import peak_signal_noise_ratio as psnr_fn


class PDESolver(nn.Module):
    #: whether the solver needs the nonlocal weights (wxy, wyx)
    needs_weights = False
    #: see module docstring
    reset_patience = False
    strict = True
    #: report u^{n-1} instead of u^n as the solution at step n (see FractionalHeat)
    lagged_output = False

    def __init__(self, max_steps: int, patience: int = 100, save_times: Sequence[int] = ()):
        super().__init__()
        self.max_steps = max_steps
        self.patience = patience
        self.save_times = set(save_times)

    def prepare(self, u0: torch.Tensor, wxy=None, wyx=None) -> None:
        """Hook to precompute quantities that do not change along the evolution."""

    def step(self, u: torch.Tensor) -> torch.Tensor:
        """One iteration u^n -> u^{n+1} of the numerical scheme."""
        raise NotImplementedError

    @torch.no_grad()
    def forward(self, u0: torch.Tensor, gt: Optional[torch.Tensor] = None,
                wxy: Optional[torch.Tensor] = None, wyx: Optional[torch.Tensor] = None) -> Dict:
        """Evolve u_0 and return a dict with

        * ``pred``: the denoised image (best-PSNR iterate if ``gt`` is given),
        * ``psnr``, ``psnr_iter``: its PSNR and iteration index (only with ``gt``),
        * ``list``: [(n, u^n)] for n in ``save_times`` (n = 0 is the input).
        """
        self.prepare(u0, wxy, wyx)
        u = u0.clone()
        saved = [(0, u.clamp(0, 1))] if 0 in self.save_times else []
        best_img, best_psnr, best_iter, bad = u, None, 0, 0
        if gt is not None:
            best_psnr = psnr_fn(u, gt, data_range=1.0).item()

        for n in range(1, self.max_steps + 1):
            u_new = self.step(u)
            out = u if self.lagged_output else u_new
            if n in self.save_times:
                saved.append((n, out.clamp(0, 1)))
            if gt is not None:
                psnr = psnr_fn(u_new, gt, data_range=1.0).item()
                if psnr > best_psnr or (not self.strict and psnr == best_psnr):
                    best_psnr, best_iter, best_img = psnr, n, out.clamp(0, 1)
                    if self.reset_patience:
                        bad = 0
                else:
                    bad += 1
                    if bad >= self.patience:
                        break
            u = u_new

        if gt is None:
            return {"pred": u.clamp(0, 1), "list": saved}
        return {"pred": best_img, "psnr": best_psnr, "psnr_iter": best_iter, "list": saved}

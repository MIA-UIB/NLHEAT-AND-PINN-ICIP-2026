"""Unrolled physics-informed CNN (PICNN), Section 3.1.

The stage network f_theta (a light DRUNet) is unfolded into K stages in a recurrent
manner, the output of each stage being the input of the next one:

    u^0 = u_0,    u^{n+1} = f_theta(u^n),   n = 0, ..., K-1,

with the parameters theta shared across stages. The intermediate states {u^n}_{n=0}^K
play the role of successive time steps of the PDE and are used by the physics-informed
loss (Eq. (6), see ``src.utils.losses``). The initial condition u(0) = u_0 is therefore
enforced by the architecture itself, and the only network input is u_0: the weights
omega are needed for training only, not at inference.
"""
from torch import nn

from .drunet import LightDRUNet


class PICNN(nn.Module):
    def __init__(self, stages: int):
        super().__init__()
        self.stages = stages
        self.drunet = LightDRUNet()

    def forward(self, u0):
        states = [u0]
        u = u0
        for _ in range(self.stages):
            u = self.drunet(u)
            states.append(u)
        return {"pred": states[-1], "img_list": states}

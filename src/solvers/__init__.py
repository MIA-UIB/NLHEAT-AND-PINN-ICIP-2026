"""PDE-based denoisers compared in Table 1 of the paper."""
from .base import PDESolver
from .local import CatteEtAl, Heat, PeronaMalik, TVFlow, YouKaveh
from .nonlocal_models import FractionalHeat, NLHeat, NLMeans

SOLVERS = {
    "heat": Heat,
    "tvflow": TVFlow,
    "perona_malik": PeronaMalik,
    "catte_et_al": CatteEtAl,
    "you_kaveh": YouKaveh,
    "nlmeans": NLMeans,
    "fractional_heat": FractionalHeat,
    "nlheat": NLHeat,
}


def build_solver(name: str, **params):
    if name not in SOLVERS:
        raise ValueError(f"Unknown solver '{name}'. Available: {sorted(SOLVERS)}")
    return SOLVERS[name](**params)

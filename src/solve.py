"""Denoise a dataset with a PDE-based model (Table 1 of the paper).

Examples:
    python src/solve.py solver=nlheat noise_sigma=25
    python src/solve.py solver=perona_malik noise_sigma=10 device=cuda
    python src/solve.py solver=nlheat oracle=false solver.params.max_steps=200
"""
import sys
from pathlib import Path

# Run as `python src/<script>.py` from the repository root: make `src` importable as a package
sys.path[0] = str(Path(__file__).resolve().parents[1])

import hydra
import torch
from hydra.utils import to_absolute_path
from omegaconf import DictConfig, OmegaConf
from torchvision.utils import save_image
from tqdm import tqdm

from src.data import ipol_dataset
from src.utils.metrics import image_metrics, write_results
from src.operators.weights import NLMeansWeights
from src.solvers import build_solver


@hydra.main(config_path="../configs", config_name="solve", version_base="1.3")
def main(cfg: DictConfig):
    print(OmegaConf.to_yaml(cfg, resolve=True))
    device = torch.device(cfg.device)
    out_dir = Path(to_absolute_path(cfg.output_dir))

    dataset = ipol_dataset(to_absolute_path(cfg.data), cfg.noise_sigma, cfg.seed)
    solver = build_solver(cfg.solver.name, **cfg.solver.get("params", {})).to(device)
    weights = NLMeansWeights(**cfg.solver.weights).to(device) if solver.needs_weights else None

    rows = []
    for noisy, target, name in tqdm(dataset, desc=cfg.solver.name):
        noisy, gt = noisy[None].to(device), target["gt"][None].to(device)
        wxy, wyx = weights(noisy) if weights is not None else (None, None)
        out = solver(noisy, gt if cfg.oracle else None, wxy, wyx)

        rows.append({"image": name, **image_metrics(out["pred"], gt), "iter": out.get("psnr_iter", "")})
        if cfg.save_images:
            (out_dir / "images").mkdir(parents=True, exist_ok=True)
            save_image(out["pred"], out_dir / "images" / f"{name}_{cfg.solver.name}.png")
            save_image(noisy, out_dir / "images" / f"{name}_noisy.png")
            for n, u in out["list"]:
                save_image(u, out_dir / "images" / f"{name}_{cfg.solver.name}_n{n}.png")

    mean = write_results(rows, out_dir)
    print(f"[{cfg.solver.name}, sigma={cfg.noise_sigma}] " + "  ".join(f"{k.upper()} {v:.4f}" for k, v in mean.items()))
    print(f"Results saved to {out_dir}")


if __name__ == "__main__":
    main()

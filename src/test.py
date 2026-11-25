"""Evaluate a trained PICNN on IPOL (Table 2 of the paper).

Only the network is used at inference: the nonlocal weights are not needed.

Examples:
    python src/test.py noise_sigma=10                       # checkpoints/picnn_nlheat_s10.pt
    python src/test.py noise_sigma=25 checkpoint=logs/picnn_nlheat_s25/checkpoints/best.ckpt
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
from src.networks import PICNN


def load_picnn(path: str, device) -> PICNN:
    """Load a released checkpoint (``checkpoints/*.pt``) or a Lightning checkpoint from ``train.py``."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    state = {k.removeprefix("model."): v for k, v in ckpt["state_dict"].items()}
    meta = ckpt["meta"]
    print(f"Loaded {path}: {meta}")
    model = PICNN(meta["stages"])
    model.load_state_dict(state)
    return model.to(device).eval()


@hydra.main(config_path="../configs", config_name="test", version_base="1.3")
def main(cfg: DictConfig):
    print(OmegaConf.to_yaml(cfg, resolve=True))
    device = torch.device(cfg.device)
    out_dir = Path(to_absolute_path(cfg.output_dir))
    model = load_picnn(to_absolute_path(cfg.checkpoint), device)
    dataset = ipol_dataset(to_absolute_path(cfg.data), cfg.noise_sigma, cfg.seed)

    rows = []
    with torch.no_grad():
        for noisy, target, name in tqdm(dataset, desc="PICNN"):
            noisy, gt = noisy[None].to(device), target["gt"][None].to(device)
            pred = model(noisy)["pred"]
            rows.append({"image": name, **image_metrics(pred, gt)})
            if cfg.save_images:
                (out_dir / "images").mkdir(parents=True, exist_ok=True)
                save_image(pred.clamp(0, 1), out_dir / "images" / f"{name}_picnn.png")

    mean = write_results(rows, out_dir)
    print(f"[PICNN, sigma={cfg.noise_sigma}] " + "  ".join(f"{k.upper()} {v:.4f}" for k, v in mean.items()))
    print(f"Results saved to {out_dir}")


if __name__ == "__main__":
    main()

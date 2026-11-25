"""Quality metrics reported in the paper (PSNR, SSIM, SAM) and result writing helpers."""
import csv
from pathlib import Path
from typing import Dict, List

import torch
from torchmetrics.functional.image import peak_signal_noise_ratio as PSNR
from torchmetrics.functional.image import spectral_angle_mapper as SAM
from torchmetrics.functional.image import structural_similarity_index_measure as SSIM

METRICS = ("psnr", "ssim", "sam")


@torch.no_grad()
def image_metrics(pred: torch.Tensor, gt: torch.Tensor) -> Dict[str, float]:
    """PSNR (dB) and SSIM for images in [0, 1], and SAM (radians) between colour vectors.

    ``pred`` and ``gt`` are single images [1, C, H, W]. For SAM, values are clipped to
    [1e-3, 1] to avoid undefined angles on black pixels.
    """
    pred, gt = pred.float().cpu(), gt.float().cpu()
    return {
        "psnr": PSNR(gt, pred, data_range=1.0).item(),
        "ssim": SSIM(gt, pred, data_range=1.0).item(),
        "sam": SAM(gt.clamp(1e-3, 1), pred.clamp(1e-3, 1)).item(),
    }


def write_results(rows: List[Dict], out_dir: Path) -> Dict[str, float]:
    """Write per-image metrics (``metrics.csv``) and their mean (``metrics_mean.csv``)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    keys = list(rows[0].keys())
    with open(out_dir / "metrics.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    mean = {m: sum(r[m] for r in rows) / len(rows) for m in METRICS}
    with open(out_dir / "metrics_mean.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(METRICS))
        w.writeheader()
        w.writerow(mean)
    return mean

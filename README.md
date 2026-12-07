# The Nonlocal Heat Equation: Bridging PDE Modeling and Physics-Informed CNNs

**The Nonlocal Heat Equation: Bridging PDE Modeling and Physics-Informed Convolutional Neural Networks**  
Bartomeu Garau, Catalina Sbert, Joan Duran*  
*Dept. of Mathematics and Computer Science & IAC3, Universitat de les Illes Balears*

[![ICIP 2026](https://img.shields.io/badge/IEEE-ICIP%202026-blue.svg)](https://ieeexplore.ieee.org/abstract/document/11630463)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c.svg)](https://pytorch.org)

---

## 📄 Abstract

State-of-the-art image restoration methods rely primarily on deep learning, which provides powerful representations but often lacks interpretability and demands more data than model-based approaches. In this work, we propose a novel nonlocal heat equation for image denoising and evaluate its performance against classical diffusion PDEs. We further study its integration as a physics-informed loss within a convolutional neural network, bridging mathematical modeling and modern deep learning. Numerical experiments show improved edge and texture preservation, as well as increased robustness to noise, compared to classical diffusion models. Although not intended to compete with fully supervised approaches, the proposed framework is particularly relevant for applications with limited reference data.

<!-- TODO: add a screenshot of Fig. 1 of the paper -->
<p align="center"><img src="data/figures/fig1_asymptotic.png" width="90%"></p>

---

## 🛠 Environment

#### 💡 Option 1: Using pip (`requirements.txt`)

1. Clone the repository:

   ```bash
   git clone https://github.com/MIA-UIB/NLHEAT-AND-PINN-ICIP-2026.git
   cd NLHEAT-AND-PINN-ICIP-2026
   ```

2. Create a virtual environment (Python ≥ 3.10) and install the dependencies:

   ```bash
   python -m venv .venv && source .venv/bin/activate
   pip install -r requirements.txt
   ```

#### 📦 Option 2: Using Conda

1. Create and activate the environment:

   ```bash
   conda create -n nlheat python=3.11 && conda activate nlheat
   ```

2. Install the dependencies:

   ```bash
   pip install -r requirements.txt
   ```

> [!TIP]
> Everything runs on CPU by default. Add `device=cuda` (or `device=mps` on Apple silicon) to `solve.py` and `test.py`, and `accelerator=gpu` to `train.py`.

---

## 📂 Data

- **IPOL** (test set): the 18 images of the [NL-means IPOL article](https://doi.org/10.5201/ipol.2011.bcm_nlm), already included in `data/IPOLmini`.
- **CBSD68** (training set, only needed to train): download it, e.g. from [here](https://github.com/clausmichele/CBSD68-dataset), and pass the folder containing `0000.png … 0067.png` with `data=/path/to/CBSD68`.

Noisy images are generated with additive white Gaussian noise of standard deviation `noise_sigma` and a fixed seed, so every run sees exactly the same noise.

---

## 🔥 Nonlocal heat equation

Denoise the IPOL images with the proposed equation:

```bash
python src/solve.py solver=nlheat noise_sigma=25
```

The same script runs every PDE model compared in the paper: `heat`, `tvflow`, `perona_malik`, `catte_et_al`, `you_kaveh`, `nlmeans`, `fractional_heat` and `nlheat`:

```bash
python src/solve.py solver=perona_malik noise_sigma=10
```

The parameters used in the paper for each noise level live in `configs/solver/`, and any of them can be changed from the command line (e.g. `solver.params.dt=0.05`). Metrics and denoised images are saved to `results/`.

---

## 🧠 Physics-informed CNN

#### ✅ Test

Pretrained networks for σ = 10 and σ = 25 are included in `checkpoints/`:

```bash
python src/test.py noise_sigma=10
```

#### 🏋️ Train

Train the network on CBSD68 with the nonlocal physics-informed loss:

```bash
python src/train.py picnn=nlheat noise_sigma=10 data=/path/to/CBSD68
```

The other losses of the paper are `heat`, `tvflow`, `perona_malik` and `baseline` (supervised MSE). Checkpoints and TensorBoard logs are saved to `logs/`, and a trained model can be evaluated with:

```bash
python src/test.py noise_sigma=10 checkpoint=logs/picnn_nlheat_s10/checkpoints/best.ckpt
```

> [!NOTE]
> With the nonlocal loss, the weights of all training crops are precomputed and kept in memory (~9.5 GB for CBSD68 with a 15×15 window). Add `weights_device=cuda` to compute them on the GPU.

---

## 📊 Results


<!-- TODO: add a screenshot of Fig. 2 or Fig. 3 of the paper -->
<p align="center"><img src="data/figures/fig2_pde_comparison.png" width="100%"></p>


---

## 📌 Citation

If you find this work useful, please cite:

```bibtex
@inproceedings{garau2026nonlocal,
  title     = {The Nonlocal Heat Equation: Bridging {PDE} Modeling and Physics-Informed Convolutional Neural Networks},
  author    = {Garau, Bartomeu and Sbert, Catalina and Duran, Joan},
  booktitle = {Proc. IEEE International Conference on Image Processing (ICIP)},
  year      = {2026}
}
```

## 🙏 Acknowledgements

This work was funded by MCIN/AEI/10.13039/501100011033 and by ``ERDF A way of making Europe'', European Union, under grant PID2021-125711OB-I00.
Bartomeu Garau is grateful for the funding provided by the Conselleria d'Educació i Universitats (GOIB) under grant FPU2025-008-C.
The authors gratefully acknowledge the supercomputing resources provided by the Balearic Islands Centre for Supercomputing and AI (BSAI).

The network in `src/networks/drunet.py` is adapted from the DRUNet of [KAIR](https://github.com/cszn/KAIR) (Kai Zhang, MIT License), and `src/operators/gaussian.py` from a [PyTorch forum post](https://discuss.pytorch.org/t/is-there-anyway-to-do-gaussian-filtering-for-an-image-2d-3d-in-pytorch/12351/8) by Adrian Sahlman. The test images are from [Buades, Coll & Morel (IPOL 2011)](https://doi.org/10.5201/ipol.2011.bcm_nlm).

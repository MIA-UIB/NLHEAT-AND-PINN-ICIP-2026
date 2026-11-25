# CLAUDE.md

Code release of the ICIP 2026 paper "The Nonlocal Heat Equation: Bridging PDE Modeling and
Physics-Informed Convolutional Neural Networks". See README.md for the method, usage and results.

## Commands (run from the repository root)
```bash
python src/solve.py solver=nlheat noise_sigma=25      # PDE solver on data/IPOLmini (Table 1)
python src/test.py noise_sigma=10                     # released PICNN checkpoint (Table 2)
python src/train.py picnn=nlheat noise_sigma=10 data=/path/to/CBSD68
```
Hydra overrides use dot notation (`solver.params.dt=0.1`). Configs: `configs/{solve,test,train}.yaml`,
`configs/solver/*.yaml` (Table 1 parameters, per-sigma `best:` tables), `configs/picnn/*.yaml` (Table 2).
The entry scripts put the repository root on `sys.path[0]` so that `src.*` imports work.

## Layout
- `src/operators/`: local FD operators, nonlocal sums, NL-means weights (Eq. 3), Gaussian filter.
- `src/solvers/`: `PDESolver` base loop with oracle (best-PSNR) stopping; local and nonlocal models.
- `src/networks/`: light DRUNet stage network, `PICNN` unrolling.
- `src/data/`: IPOL and CBSD68 (seeded AWGN, NL-weight precomputation).
- `src/utils/`: losses (NL-heat physics-informed loss, Eq. 6), metrics, Lightning module.

## Conventions
- Nonlocal weights have shape [B, H, W, 1, q^2] (row-major window offsets); `wyx` is the transpose omega(y, x).
- Solvers return a dict with `pred`, `psnr`, `psnr_iter`, `list`.
- The `strict` / `reset_patience` / `lagged_output` flags and `max_steps` values reproduce the paper
  numbers exactly; do not change them without re-checking Table 1.

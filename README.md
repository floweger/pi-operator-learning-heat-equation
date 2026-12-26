# Physics-Informed Operator Learning for the Heat Equation

**A cost-accuracy study including data generation**

This repository contains the code, configurations and results of a seminar
project at the Signal Processing and Speech Communication Laboratory (SPSC),
Graz University of Technology (supervisors: Bernhard Geiger and Martin
Wellenhof-Karner).

Neural operators can be trained on solutions from a classical solver (data
loss), on the residual of the PDE (physics loss), or on both. This project
compares the three training regimes for two architectures, the DeepONet and the
FNO/PINO, and counts the **total cost**: generating the FEM training data *and*
training the network, in seconds and in FLOPs.

## Problem

Steady diffusion on the unit square,

    -div( kappa(x) grad u(x) ) = 1   in (0,1)^2,      u = 0 on the boundary,

with a log-normal random coefficient kappa = exp(0.5 g), where g is a Gaussian
random field with correlation length 0.1. Reference solutions come from a
bilinear FEM solver (scikit-fem) on a 65 x 65 grid.

## Main results

![Test error over total cost](results/figures/cost_accuracy.png)

*Test error over the total cost in seconds (FEM solutions plus training until
the run is within 5 % of its best validation error), for every architecture,
regime and budget; labels give the number of fields n, mean over three seeds.
The gray line is the Pareto front: no other setting is both cheaper and more
accurate. Up to about 300 s the front consists of data-only models; above
that, physics-only PINO and data-only FNO alternate, and the hybrid PINO with
2048 labeled fields is the most accurate setting. No physics-informed DeepONet
lies on the front. A follow-up with finer validation and a hybrid PINO with the
physics term only on the labeled fields is shown in
[`cost_accuracy_followup.png`](results/figures/cost_accuracy_followup.png).*

- **PINO uses the physics loss well.** Without a single FEM solution, a
  physics-only PINO is more accurate than a data-only FNO at every budget; a
  coefficient field without its solution is worth about two labeled fields.
- **For this cheap solver, physics pays off through accuracy, not saved data
  cost.** With 2048 fields, physics only lowers the test error by 17 % at a
  19 % higher total cost. From the cost model, physics only becomes both
  cheaper and more accurate once one solution costs about 16 times more.
- **The physics-informed DeepONet fails at the size chosen for data only**
  (test error about 10 %). Neither the way the derivatives are computed, nor
  the conditioning of the loss, nor the number of sensors explains this. A
  larger model, or giving the trunk the coefficient at the query point,
  lowers the error to about 2.4-3 %, but no physics-informed DeepONet is on
  the Pareto front.

## Setup

Python 3.12. Install PyTorch for your platform first (see
<https://pytorch.org/get-started/locally/>; the runs used `torch 2.14.0` with
CUDA 12.6), then the remaining packages:

    python -m venv .venv
    .venv\Scripts\activate          # Windows; on Linux/macOS: source .venv/bin/activate
    pip install -r requirements.txt

All scripts are run from the repository root.

## Reproducing the results

**1. Generate the data.** Datasets are not part of the repository. They are
regenerated with fixed seeds (training pool: seed 0, validation: seed 1,
test: seed 2):

    python src/generate_data.py --config configs/data_train.yaml
    python src/generate_data.py --config configs/data_val.yaml
    python src/generate_data.py --config configs/data_test.yaml
    python src/generate_data.py --config configs/data_train_kappa_only_n8192.yaml   # only for the 8192-field run

**2. Train.** Every run is defined by one YAML file in `configs/`:

    python src/train.py --config configs/<run_name>.yaml

Each run writes `config.yaml`, `metrics.json` (test, validation and training
error, best step, training time) and a checkpoint to `results/<run_name>/`.
The `config.yaml` and `metrics.json` of all runs of the study are included in
this repository; the checkpoints are not. The `git_hash` field in these files
refers to the private development history and cannot be looked up here.

**3. Cost model and figures.**

    python src/benchmark_cost.py            # FLOPs per step and FEM cost
    python src/plot_cost_accuracy.py        # cost-accuracy plots and Pareto front

The other `src/plot_*.py`, `src/summarize_*.py` and `src/check_*.py` scripts
create the remaining figures and tables in `results/figures/`. Scripts that
evaluate trained models (for example `plot_prediction.py`,
`check_conditioning.py`, `error_spectrum.py`) need the checkpoints, so the
corresponding runs have to be trained first.

**Tests:**

    pip install pytest
    python -m pytest tests

## Repository structure

    configs/    YAML configurations of all data sets and training runs
    src/        FEM solver, data generation, models, losses, training, evaluation and plots
    tests/      unit and end-to-end tests
    results/    config.yaml and metrics.json of every run, cost benchmark, figures

Run name prefixes: `budget_`/`seed_budget_` (DeepONet, data only),
`tune_lambda_`/`physics_lambda_` (DeepONet, hybrid and physics only),
`dgrid_` (DeepONet with the finite-difference residual), `pino_` (FNO/PINO),
`ablation_` and `diag_` (ablations and diagnostics), `nomad_` (nonlinear
decoder, exploratory).

## AI assistance

An AI assistant (Claude by Anthropic) was used during this project: it
reviewed the code, wrote tests, evaluation and plotting scripts and several
model variants from the author's decisions, and helped with the text of the
report. All code was reviewed and all runs were started and checked by the
author.

## License

MIT, see [LICENSE](LICENSE).

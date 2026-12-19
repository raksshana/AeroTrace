# AeroTrace

Resilient aerial navigation and sensor-fusion testbed: a 2D motion simulator,
an inertial dead-reckoning baseline, a linear Kalman filter, and a
bias-estimating Kalman filter, implemented from first principles in NumPy and
evaluated under simulated position-fix outages and accelerometer bias.

**Status:** 2D Python prototype. Results are from synthetic data only.
See [`docs/experiments.md`](docs/experiments.md) for measured results and
their limits.

## Setup

```bash
python3.12 -m venv .venv
.venv/bin/pip install -e ".[dev]"
.venv/bin/pytest
```

## Run an experiment

```bash
.venv/bin/python -m aerotrace.experiments.run_2d --config configs/synthetic_outage.yaml
.venv/bin/python -m aerotrace.experiments.run_2d --config configs/synthetic_outage.yaml --trials 200
```

This writes metrics, estimator histories, and three figures (trajectory,
error with uncertainty, and innovations) to `results/<config name>/`.

Accelerometer-bias sweep, comparing the plain filter with the bias-estimating filter:

```bash
.venv/bin/python -m aerotrace.experiments.bias_sweep --config configs/synthetic_outage.yaml --trials 200
```

## Layout

| Path | Contents |
| --- | --- |
| `python/aerotrace/simulation/` | Analytic ground truth, synthetic accelerometer and position fixes, outages |
| `python/aerotrace/estimation/` | Dead reckoning, linear Kalman filter, and bias-estimating Kalman filter, NumPy from first principles |
| `python/aerotrace/evaluation/` | RMSE, drift, uncertainty and NEES against ground truth |
| `python/aerotrace/visualization/` | Matplotlib figures |
| `configs/` | Scenario definitions (seed, rates, noise, outages) |
| `tests/python/` | pytest suite |
| `python/aerotrace/experiments/` | End-to-end runner (simulate, estimate, evaluate, plot) |
| `docs/estimation_math.md` | Derivation of every filter equation and design choice |
| `docs/experiments.md` | Scenarios, metric definitions, measured results |

All data is currently synthetic. "Position fixes" are synthetic GNSS-like
Cartesian observations, not real satellite measurements.

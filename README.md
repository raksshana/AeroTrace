# AeroTrace

Resilient aerial navigation and sensor-fusion testbed: a 2D motion simulator,
an inertial dead-reckoning baseline, a linear Kalman filter, a
bias-estimating Kalman filter, and an innovation-gated (outlier-rejecting) filter, implemented from first principles in NumPy
(with a verified C++ port) and evaluated under simulated position-fix outages
and accelerometer bias.

**Status:** 2D Python prototype. Results are from synthetic data only.
See [`docs/experiments.md`](docs/experiments.md) for measured results and
their limits.

## Setup

```bash
python3.12 -m venv .venv
.venv/bin/pip install -e ".[dev]"
.venv/bin/pytest
```

## C++ implementation

The same three estimators are implemented in C++17 with Eigen, and verified
against the Python reference to within floating-point rounding (about 1e-13 m
over 12,001 steps). Details are in [`docs/cpp_port.md`](docs/cpp_port.md).

```bash
cmake -S . -B build -G Ninja      # fetches pinned Eigen and GoogleTest
cmake --build build
ctest --test-dir build            # C++ unit tests
.venv/bin/pytest                  # Python tests, incl. C++ vs Python agreement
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

Drifting-bias sweep (plain filter, bias filter assuming a constant bias, and bias filter modeling drift):

```bash
.venv/bin/python -m aerotrace.experiments.drift_sweep --config configs/synthetic_outage.yaml --trials 200
```

Position-fix outliers, comparing the plain filter with the innovation-gated filter:

```bash
.venv/bin/python -m aerotrace.experiments.outlier_sweep --config configs/synthetic_outage.yaml --outlier-std 20 --trials 200
```

3D simulator preview (simulated flight, IMU readings, and IMU-only drift):

```bash
.venv/bin/python -m aerotrace.experiments.run_sim3d --config configs/sim3d_default.yaml --trials 30
```

3D error-state Kalman filter (IMU + position fixes; nominal, and with IMU biases plus a 30 s outage):

```bash
.venv/bin/python -m aerotrace.experiments.run_eskf3d --config configs/sim3d_default.yaml --trials 50
.venv/bin/python -m aerotrace.experiments.run_eskf3d --config configs/sim3d_bias_outage.yaml --trials 50
```

Gate-lockout study (gated filter vs. lockout recovery and Huber down-weighting, on an outlier-burst stress test and under normal outlier conditions):

```bash
.venv/bin/python -m aerotrace.experiments.lockout_study --trials 200
```

## Layout

| Path | Contents |
| --- | --- |
| `python/aerotrace/simulation/` | Analytic 2D and 3D ground truth; synthetic accelerometer, gyroscope and position fixes; outages, outliers, stress bursts |
| `python/aerotrace/geometry/` | 3D rotations: quaternions, rotation matrices, axis-angle (conventions in `docs/estimation_math.md` §14) |
| `python/aerotrace/estimation/` | Dead reckoning, linear Kalman filters (plain, bias-estimating, gated/robust), 3D strapdown integration, and a 3D error-state Kalman filter, NumPy from first principles |
| `python/aerotrace/evaluation/` | RMSE, drift, uncertainty and NEES against ground truth |
| `python/aerotrace/visualization/` | Matplotlib figures |
| `include/aerotrace/`, `src/` | C++ estimators, I/O, and the `aerotrace_replay` program |
| `tests/cpp/` | GoogleTest suite |
| `configs/` | Scenario definitions (seed, rates, noise, outages) |
| `tests/python/` | pytest suite |
| `python/aerotrace/experiments/` | End-to-end runner (simulate, estimate, evaluate, plot) |
| `docs/estimation_math.md` | Derivation of every filter equation and design choice |
| `docs/experiments.md` | Scenarios, metric definitions, measured results |
| `docs/cpp_port.md` | C++ design decisions and verification against Python |

All data is currently synthetic. "Position fixes" are synthetic GNSS-like
Cartesian observations, not real satellite measurements.

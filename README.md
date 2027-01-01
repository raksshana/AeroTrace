# AeroTrace

**AeroTrace estimates where an aircraft is, and how sure it is, by fusing imperfect sensors.**

It is a navigation and sensor-fusion research testbed. Kalman filters are
built from first principles in NumPy, with a verified C++ port of the 2D
filters. Each one is tested against a simulator that knows the true answer,
so every claim about accuracy and honesty is *measured*, not assumed.

> **Status:** 2D and 3D estimators working on synthetic data, and the 3D
> filter running on **two real recorded drone flights** (EuRoC MH_01_easy
> and V1_01_easy): with synthetic position fixes, and with the real cameras
> (one or both) and no position fixes at all (MSCKF). Measured results and their limits are in
> [`docs/experiments.md`](docs/experiments.md).

---

## The problem

An aircraft or drone needs to know its position at every moment, but every
sensor it carries is flawed:

| Sensor | What it measures | Strength | Weakness |
|---|---|---|---|
| **IMU** (accelerometer + gyroscope) | acceleration and rotation rate, ~200×/s | fast, always available, cannot be jammed | small errors add up; position **drifts** without bound |
| **GPS / GNSS** | position, ~1×/s | does not drift | noisy; can **drop out** (outages) or be **badly wrong** (outliers) |

Neither is good enough alone. **Sensor fusion** combines them so each covers
the other's weakness. A navigation system must also be **honest**: being
wrong while *knowing* it is uncertain is safe; being wrong while confident
is dangerous. AeroTrace measures both accuracy and honesty.

## How it works

```
  Sensors                              Estimator                        Output
  ─────────                            ─────────                        ──────
  Accelerometer ─┐
  Gyroscope ─────┼──►  Kalman filter: predict with the IMU,    ──►  position, velocity,
  GPS fixes ─────┘     correct with GPS, check each reading          orientation, sensor biases
                       (is it trustworthy?), track uncertainty        + honest uncertainty
```

A **Kalman filter** repeats two steps:

1. **Predict.** Move the estimate forward using the IMU. Uncertainty grows.
2. **Correct.** When a GPS fix arrives, blend it in, weighted by how much
   each source is trusted. Uncertainty shrinks.

It always keeps a best guess **and** a measure of how sure it is (the
covariance).

Every experiment runs against a **simulator** that generates a known "true"
flight plus realistic noisy sensor readings. Errors can therefore be
measured exactly, over hundreds of random runs, with the true answer never
visible to the estimators.

## What has been built

Each step tests one way the real world goes wrong, and whether the filter
copes *and stays honest*:

| Step | Real-world problem | What was built | Result (synthetic, many seeds) |
|---|---|---|---|
| 2D baseline | IMU alone drifts | dead reckoning vs. linear Kalman filter | filter holds about 1.2 m median RMSE with 2 m GPS noise |
| GPS outage | fixes disappear | covariance grows honestly during gaps | the filter coasts on the IMU and knows it is less sure |
| Sensor bias | accelerometer has a built-in offset | bias-estimating Kalman filter | learns the offset and removes the drift it caused |
| Bias drift | that offset wanders | bias modelled as a random walk | keeps tracking the moving bias |
| Outliers | some GPS fixes are garbage | innovation gate (reject surprising fixes) | 20 m outliers at 10 %: error 3.5 → 1.3 m, honesty restored (NEES 28 → 4.2) |
| Gate lockout | a fooled gate rejects all good fixes | recovery after N rejections; Huber weighting | lockout on burst stress test: 34.5 % → 0 % (N = 5) |
| 3D simulator | real aircraft tilt, turn and feel gravity | quaternion toolkit, 3D IMU + GPS simulation, strapdown integration | perfect sensors integrate back to the truth within 1 mm over 20 s |
| 3D filter | orientation is nonlinear | error-state Kalman filter (ESKF), 15 error states | position 2.2 m, tilt 0.33°, heading 2.3°, honest (NEES 15.2 vs 15); IMU-only: 2.6 km |
| 3D robustness | outliers and lockout in 3D | χ² gate + "suspend the gate" lockout recovery; Huber down-weighting | lockout on burst stress tests: up to 43 % → 0 % (both); the 2D-style reset made it worse (59 %); with frequent outliers suspend is more accurate, Huber has smaller worst cases; neither fully restores honesty |
| Real IMU data | real sensors are noisier than their datasheet and biased | EuRoC loader, start-up alignment, noise tuning by NIS | real drone IMU + 1 m synthetic fixes: 1.35 m position error (fixes alone: 2.1 m); NIS-tuned filter honest against the reference (NEES 8.3 vs 9); learns the real gyro and accel biases; IMU alone drifts 21 m in 30 s. Second flight with the same settings: 1.31 m, position honest; its reference attitude appears offset by about 2.5° |
| Camera check | cameras need exact calibration and timing before a filter can use them | camera model with lens distortion (NumPy), EuRoC camera loader, corner tracking (OpenCV), epipolar geometry check | stereo matches fit the calibration to 0.09 px; tracks over 0.25 s fit the reference motion to 0.19 px; clocks agree to 0.2 ms; independently confirms the second flight's reference attitude is off |
| Camera aiding (simulated) | no GPS at all; only an IMU and a camera | MSCKF: a sliding window of past poses, corrected by how tracked image points move; simulated camera and landmarks | no position fixes: 0.75 m position error over 614 m (IMU alone: 6 km), and honest (NEES 3.0 / 2.8 / 2.8 vs 3 for position / velocity / attitude; camera NIS 1.005 vs 1); a 3° camera-mounting error goes undetected by the filter |
| Camera aiding (real) | the same on real recordings | MSCKF on the real IMU and images, detection of standing still from the images, a constraint that keeps heading unobservable | no position fixes: 0.3–0.5 m position error on both flights (IMU alone: 2–5 km); heading drifts 3–6°; the constraint brought heading NEES from 23–311 down to 1.2–7.7 (ideal 1): far more honest, not fully |
| Stereo camera aiding (real) | one camera cannot see depth without moving | MSCKF with both EuRoC cameras: each feature is also matched into the second camera (checked against the calibrated geometry) | 0.13–0.38 m position error (best 0.24 m on MH_01, 0.13 m on V1_01); final error lower than one camera on all four runs; no rest detection needed; not better on every run (MH_01, 20 poses: 0.38 vs 0.30 m) |
| C++ port | flight software is C++ | 2D filters in C++17 / Eigen | matches Python to ~1e-13 m |

## Quick start

**1. Install** (Python 3.12):

```bash
python3.12 -m venv .venv
.venv/bin/pip install -e ".[dev]"
.venv/bin/pip install -e ".[dev,vision]"   # optional: OpenCV, for the camera experiments
```

**2. Run the tests:**

```bash
.venv/bin/pytest
```

**3. Run your first experiment:** a 2D flight with a 30 s GPS outage,
comparing dead reckoning with the Kalman filter.

```bash
.venv/bin/python -m aerotrace.experiments.run_2d --config configs/synthetic_outage.yaml
```

Results (metrics as JSON and figures as PNG) are written to
`results/<experiment name>/`. Every result file records the config, the
random seed and the exact code version that produced it.

**4. Try the 3D filter:**

```bash
.venv/bin/python -m aerotrace.experiments.run_eskf3d --config configs/sim3d_default.yaml --trials 50
```

## All experiments

Every experiment is reproducible: the same config and seed give the same
numbers. `--trials N` runs N random seeds; the same seeds are used for every
estimator being compared.

**2D**

```bash
# Dead reckoning vs. Kalman filter (one run, or many seeds)
.venv/bin/python -m aerotrace.experiments.run_2d --config configs/synthetic_outage.yaml --trials 200
# Accelerometer bias: plain filter vs. bias-estimating filter
.venv/bin/python -m aerotrace.experiments.bias_sweep --config configs/synthetic_outage.yaml --trials 200
# Drifting bias: constant-bias model vs. random-walk model
.venv/bin/python -m aerotrace.experiments.drift_sweep --config configs/synthetic_outage.yaml --trials 200
# GPS outliers: plain filter vs. innovation-gated filter
.venv/bin/python -m aerotrace.experiments.outlier_sweep --config configs/synthetic_outage.yaml --outlier-std 20 --trials 200
# Gate lockout: recovery after N rejections vs. Huber weighting
.venv/bin/python -m aerotrace.experiments.lockout_study --trials 200
```

**3D**

```bash
# Simulated flight, IMU readings, and how fast IMU-only navigation drifts
.venv/bin/python -m aerotrace.experiments.run_sim3d --config configs/sim3d_default.yaml --trials 30
# Error-state Kalman filter: nominal, and with IMU biases + a 30 s outage
.venv/bin/python -m aerotrace.experiments.run_eskf3d --config configs/sim3d_default.yaml --trials 50
.venv/bin/python -m aerotrace.experiments.run_eskf3d --config configs/sim3d_bias_outage.yaml --trials 50
# Outlier gating, lockout recovery and Huber weighting in the ESKF (runs seeds in parallel)
.venv/bin/python -m aerotrace.experiments.lockout_study3d --trials 100
```

**Real IMU data** (EuRoC MH_01_easy; download instructions in [`data/README.md`](data/README.md))

```bash
# Real IMU + synthetic position fixes: noise tuning, accuracy, honesty, biases
.venv/bin/python -m aerotrace.experiments.run_euroc --config configs/euroc_mh01.yaml --trials 50
# Same, with a 20 s position-fix outage during fast flight
.venv/bin/python -m aerotrace.experiments.run_euroc --config configs/euroc_mh01_outage.yaml --trials 50
# Second flight, same filter settings; then the reference-attitude check
.venv/bin/python -m aerotrace.experiments.run_euroc --config configs/euroc_v101.yaml --trials 50
.venv/bin/python -m aerotrace.experiments.euroc_reference_check --configs configs/euroc_mh01.yaml configs/euroc_v101.yaml --trials 10
# Camera geometry check: calibration, timing and reference poses (needs the vision extra)
.venv/bin/python -m aerotrace.experiments.camera_check --data data/raw/euroc/MH_01_easy.zip data/raw/euroc/V1_01_easy.zip
# MSCKF: real IMU + real cameras (mono and stereo), no position fixes (needs the vision extra)
.venv/bin/python -m aerotrace.experiments.run_msckf_euroc --config configs/msckf_euroc.yaml --trials 10
```

**Camera aiding, simulated** (IMU + simulated camera, no position fixes)

```bash
.venv/bin/python -m aerotrace.experiments.run_msckf_sim --config configs/msckf_sim.yaml --trials 50
.venv/bin/python -m aerotrace.experiments.run_msckf_sim --config configs/msckf_sim_stereo.yaml --trials 50 --output results/msckf_sim_stereo
```

**C++** (2D filters; needs CMake and Ninja; Eigen and GoogleTest are fetched at pinned versions)

```bash
cmake -S . -B build -G Ninja
cmake --build build
ctest --test-dir build      # C++ unit tests
.venv/bin/pytest            # includes the C++ vs. Python agreement check
```

## Project layout

The code is split into layers that only depend downward. Estimators never
see ground truth: they receive only an `EstimatorInputs` object (IMU
samples, GPS fixes, initial estimate).

| Path | What is in it |
|---|---|
| `python/aerotrace/simulation/` | the "true" flight (2D and 3D) and fake sensors: accelerometer, gyroscope, GPS, camera with landmarks, outages, outliers, stress bursts |
| `python/aerotrace/datasets/` | real recordings: the EuRoC loader (frames checked at the boundary) and synthetic position aiding on real data |
| `python/aerotrace/vision/` | camera model with lens distortion (pure NumPy) and the corner tracker (OpenCV) |
| `python/aerotrace/geometry/` | 3D rotation math (quaternions); conventions in `docs/estimation_math.md` §14 |
| `python/aerotrace/estimation/` | the estimators: dead reckoning, 2D Kalman filters (plain, bias-estimating, gated, robust), 3D strapdown, 3D error-state Kalman filter, MSCKF (camera aiding), start-up alignment |
| `python/aerotrace/evaluation/` | scoring against the truth: RMSE, drift, NEES, tilt and heading error |
| `python/aerotrace/visualization/` | plots (presentation only) |
| `python/aerotrace/experiments/` | command-line experiments: simulate → estimate → evaluate → plot |
| `configs/` | scenario files: seed, sensor rates, noise levels, outages, filter settings |
| `include/`, `src/`, `tests/cpp/` | C++ implementation and its GoogleTest suite |
| `tests/python/` | pytest suite |
| `docs/` | the math, the experiments, and the C++ notes |

## How correctness is checked

* **Tests with known answers.** For example: a 90° left turn sends east to
  north; a gyro bias produces exactly the textbook drift `g·b·t³/6`; perfect
  sensors integrate back to the true flight.
* **Mutation testing.** Bugs are injected on purpose (wrong signs, wrong
  frames, swapped conventions) to prove the tests catch them. Tests that
  failed to catch one were strengthened.
* **Statistical honesty checks.**
  * **NEES** asks whether the filter's confidence matches its real errors.
  * **NIS** asks whether each GPS reading is as surprising as the filter
    expected.
  * Both are checked over many seeds against their theoretical values.
* **Cross-language agreement.** The C++ filters must match Python on
  identical inputs.
* **Bit-identical regression.** New features are switched off by default
  and verified not to change any earlier result.
* **Continuous integration.** GitHub Actions builds the C++ and runs both
  test suites on every push.

## Glossary

| Term | Meaning |
|---|---|
| **IMU** | Inertial measurement unit: an accelerometer plus a gyroscope |
| **Dead reckoning / strapdown** | Working out position from the IMU alone by adding up motion; drifts over time |
| **Kalman filter** | Algorithm that blends predictions and measurements, weighted by their uncertainty |
| **ESKF** | Error-state Kalman filter: propagates the best guess with full 3D physics and runs the Kalman math on its small errors |
| **Bias** | A constant or slowly changing offset in a sensor's readings |
| **Outage / outlier** | A missing GPS fix / a badly wrong GPS fix |
| **Innovation** | The difference between a measurement and what the filter predicted ("the new information") |
| **Gating** | Rejecting a measurement whose innovation is too surprising (NIS above a χ² threshold) |
| **Lockout** | When a gated filter, already off course, rejects every good measurement and cannot recover |
| **RMSE** | Root-mean-square error: typical size of the error |
| **NEES / NIS** | Honesty scores. Error (or innovation) measured in units of the filter's own uncertainty. Honest value = number of dimensions |
| **Tilt / heading** | Roll and pitch error / yaw (compass direction) error |
| **Epipolar constraint** | A point seen from two camera positions must appear on a specific line in the second image; how far it misses (in pixels) tests calibration, timing and poses |
| **MSCKF** | Multi-State Constraint Kalman Filter: keeps recent camera poses in the state; each tracked point must be explainable by one fixed 3D position, which corrects those poses |
| **Observability constraint** | A camera cannot tell which way is north or where the start was; the standard MSCKF slowly "learns" heading anyway and becomes overconfident. The constraint adjusts its math so those two things stay unknown, as they truly are |
| **Zero-velocity update** | When the vehicle is detected to be standing still, the filter is told "velocity = 0" |
| **Static alignment** | At start-up, while still: gravity gives tilt, and the average gyro reading gives its bias |

## Limits (read before quoting results)

* **No real GPS anywhere.** "GPS fixes" are synthetic Cartesian positions,
  not real satellite measurements. On EuRoC they are generated from the
  dataset's reference trajectory plus noise of declared size.
* **Two real recordings so far** (MH_01_easy and V1_01_easy, both "easy",
  indoors, same IMU). Position accuracy and honesty carried over to the
  second; the noise scale that NIS picks did not (×8 vs ×1).
* The real data's "truth" is the dataset's reference, itself an offline
  estimate. Its positions are accurate to millimetres, but on V1_01 its
  attitude appears offset from the IMU by about 2.5°, so attitude results
  on that flight are not trustworthy.
* The simulated motion is smooth; there is no vibration, Earth rotation or
  gravity variation. Synthetic experiments use *matched* filters that know
  the true noise levels.
* Heading is only observable while the vehicle accelerates or turns, and
  only with position fixes. There is no magnetometer, and a camera cannot
  observe heading either: with camera aiding alone it drifts.
* Camera aiding uses the dataset's camera calibration as given; the filter
  cannot detect an error in it (measured in simulation).
* The observability constraint needs a reasonable start: with a 3° start
  attitude error it corrects tilt more slowly (measured in simulation).
* The C++ port covers the 2D filters only.

## Next steps

* Try the harder EuRoC flights (medium, difficult) with the same settings.
* Find out why the MSCKF is still overconfident in position on real data,
  and tune the stereo pixel noise.
* Port the 3D filter to **C++**.
* Compare a **learned sensor-reliability model** against the classical
  gating and recovery baseline built here.

## Documentation

* [`docs/estimation_math.md`](docs/estimation_math.md): every equation
  derived and explained, from the 2D filter to the 3D ESKF.
* [`docs/experiments.md`](docs/experiments.md): every experiment's setup,
  measured results, findings and limits.
* [`docs/cpp_port.md`](docs/cpp_port.md): C++ design and verification
  against Python.

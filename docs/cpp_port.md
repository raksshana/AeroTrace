# C++ port

The three estimators (dead reckoning, plain Kalman filter, bias-estimating
Kalman filter) are implemented in C++17 with Eigen. The C++ code is an
independent re-implementation: it shares no code with Python, and is
verified against the Python reference.

## Build and run

```bash
cmake -S . -B build -G Ninja          # fetches pinned Eigen 3.4.0 and GoogleTest 1.15.2
cmake --build build
ctest --test-dir build                # C++ unit tests
.venv/bin/pytest                      # Python tests, incl. C++ vs Python agreement
.venv/bin/python -m aerotrace.experiments.cpp_crosscheck \
    --config configs/synthetic_outage.yaml --bias 0.05
```

Dependencies are downloaded by CMake `FetchContent` and pinned by SHA-256,
so nothing needs to be installed system-wide. Eigen's own CMake project is
not configured; only its headers are used.

## Layout

| File | Contents |
| --- | --- |
| `include/aerotrace/types.hpp` | Streams, initial estimate, filter parameters, history |
| `include/aerotrace/linear_kf.hpp` | Generic `predict_step`, `update_step` (Joseph form, LU solve), causal `replay` |
| `include/aerotrace/models.hpp`, `src/models.cpp` | `[p, v]` and `[p, v, b]` model matrices; estimator entry points |
| `include/aerotrace/io.hpp`, `src/io.cpp` | Strictly validated CSV / key-value I/O |
| `src/replay_main.cpp` | `aerotrace_replay` command-line program |
| `tests/cpp/` | GoogleTest unit tests (35) |
| `python/aerotrace/experiments/cpp_crosscheck.py` | Export inputs, run C++, compare |
| `tests/python/test_cpp_crosscheck.py` | Agreement tests (skipped if not built) |

## Design decisions

- **Fixed-size Eigen types** (`Matrix<double, 4, 4>`, `<6, 6>`). Dimensions
  are known at compile time, so there are no heap allocations in the filter
  loop and dimension mismatches are compile errors.
- **One templated `replay` for every model.** Like the Python `linear_kf`,
  a model supplies only `N`, `H()` and `matrices(dt)`. Predict, update,
  timing policy and outage handling are written once.
- **Same numerical choices as Python.** The gain uses a partial-pivot LU
  solve, the same factorization LAPACK's `gesv` uses behind
  `numpy.linalg.solve`, never an explicit inverse. The covariance uses the
  Joseph form plus symmetrization, `dt` is computed from integer
  nanoseconds, and model matrices are cached per distinct `dt`.
- **The subprocess boundary, not language bindings.** Python talks to C++
  through files and `subprocess`, as the project plan recommends. The
  replay directory format (`imu.csv`, `fixes.csv`, `initial.csv`,
  `params.txt`) has no place for ground truth, so the C++ estimator
  *cannot* receive it.
- **Explicit errors.** Malformed input (wrong header or column count,
  non-numeric or non-finite values, non-increasing timestamps, an
  indefinite P0, unknown parameter keys, off-grid fixes) produces a
  message naming the file and row, and exit code 1. Usage errors give
  exit code 2.
- **Exact text round trip.** Python writes floats with `repr` (the shortest
  string that round-trips), and C++ writes 17 significant digits. File I/O
  therefore adds no numerical error.

## Verification

1. **C++ unit tests (35)** mirror the Python analytic tests:
   - F, B and Q closed forms; F equals the matrix exponential; the bias
     random-walk Q matches numerical quadrature; observability rank 6.
   - Exact constant-velocity and constant-acceleration propagation.
   - The hand-computed update case; Joseph form vs. simple form; updates
     never increase P.
   - Outage skipping; a filter with no fixes equals dead reckoning;
     causality; known-bias cancellation; bias learning.
   - I/O validation and exact round trip.
2. **Cross-check against Python** on identical inputs, element by element
   for every timestep: state, full covariance, innovation, S, and which
   steps were updated.

### Measured agreement

Scenario `synthetic_outage.yaml`, seed 20261218, constant bias 0.05 m/s²,
12,001 steps, measured on 2026-12-19:

| Estimator | Max position diff (m) | Max velocity diff (m/s) | Max relative P diff | Update pattern |
| --- | ---: | ---: | ---: | --- |
| Dead reckoning | 2.8e-14 | 0 | 2.2e-16 | identical |
| Kalman filter | 1.9e-14 | 1.8e-15 | 3.9e-15 | identical |
| Bias-estimating KF | 1.1e-13 | 1.2e-14 | 8.7e-13 | identical |

These differences are at the level of double-precision rounding. They come
from Eigen and NumPy/LAPACK performing the same operations in a different
order. The pytest tolerance is 1e-9 (m, or relative): four orders of
magnitude of headroom, yet far below what an algorithmic bug produces. As a
check, a deliberately broken C++ build (wrong sign on the bias term in the
position equation) failed all three agreement cases.

### Speed (indicative only)

On the same run, the C++ replay took about 1–2 ms for 12,001 steps, against
about 80 ms for the Python implementation: roughly 40–80× faster. This is a
single measurement on one laptop (Apple Silicon, Release build), timing only
the replay loop. It is not a controlled benchmark, so do not quote it as
one.

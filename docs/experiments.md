# Experiments — 2D synthetic scenarios

All data here is **synthetic**: a simulated trajectory, a simulated
world-frame accelerometer, and synthetic GNSS-like Cartesian position fixes.
Nothing below is evidence about real sensors, real GNSS, or real flight.

## Scenarios

| Config | Description |
| --- | --- |
| `configs/default.yaml` | 120 s figure-eight (100 m × 50 m), 100 Hz accelerometer (σ = 0.05 m/s²), 1 Hz fixes (σ = 2 m per axis), no outages |
| `configs/synthetic_outage.yaml` | Identical, plus a fix outage over [40, 70) s (30 fixes removed) |

Both use a **matched** filter: the filter's assumed noise equals the
simulator's true noise. This is the idealized best case. Mismatched noise,
accelerometer bias, outliers, and longer outages are not yet evaluated.

Estimators:
- **B0, dead reckoning:** accelerometer only, from the shared initial estimate.
- **B1, Kalman filter:** accelerometer prediction plus position-fix correction.

## Metrics

Defined in `python/aerotrace/evaluation/metrics.py`. Errors are Euclidean 2D
position errors in the declared world frame, with **no post-hoc alignment**.

| Metric | Definition |
| --- | --- |
| RMSE | √mean(e²) over all 12,001 timestamps |
| nominal / outage RMSE | Same, restricted to timestamps outside / inside outage windows |
| endpoint error | e at t = 120 s |
| outage drift | e(last step inside window) − e(first step inside window) |
| error at outage end | e at t = 69.99 s, just before the first post-outage fix |
| reported σ | √(P_xx + P_yy), the filter's own RMS radial uncertainty |
| mean NEES | Mean of (x̂ − x)ᵀ P⁻¹ (x̂ − x) over time (4-state; ideal = 4) |
| 95 % containment | Fraction of steps with 2D position NEES ≤ 5.991 (ideal ≈ 0.95) |

## Reproducing

```bash
.venv/bin/python -m aerotrace.experiments.run_2d --config configs/default.yaml --trials 200
.venv/bin/python -m aerotrace.experiments.run_2d --config configs/synthetic_outage.yaml --trials 200
```

Seeds 20261218 … 20261417 (config seed + 0 … 199). Outputs go to
`results/<config name>/` (gitignored). The runner records the git commit,
uncommitted-change flag, and library versions in `metrics.json` and
`trials.json`.

## Results (measured, 200 seeds, mean ± std across seeds)

Measured on 2026-12-18 with Python 3.12.4 and NumPy 2.5.5. Runs are
deterministic: re-running the commands above reproduces these numbers
exactly, and each `trials.json` records the git commit it was produced from.

| Estimator | Scenario | RMSE (m) | Endpoint error (m) | Mean NEES | 95 % containment |
| --- | --- | ---: | ---: | ---: | ---: |
| Dead reckoning | either (ignores fixes) | 41.2 ± 22.1 | 71.3 ± 38.2 | 4.01 | 0.957 |
| Kalman filter | no outage | 0.99 ± 0.16 | 0.66 ± 0.34 | 4.06 | 0.956 |
| Kalman filter | 30 s outage | 1.23 ± 0.28 | 0.67 ± 0.35 | 4.04 | 0.958 |

The effect of the outage on the Kalman filter, comparing the same seeds and
the same [40, 70) s window with and without fixes:

| Kalman filter, window [40, 70) s | No outage | With outage |
| --- | ---: | ---: |
| RMSE in window (m) | 0.80 ± 0.26 | 1.47 ± 0.72 |
| Error at t = 69.99 s (m) | 0.68 ± 0.34 | 2.08 ± 1.03 |
| Drift across window (m) | — | 1.26 ± 0.76 |

For reference, the raw position fixes alone have an RMSE of 2.82 ± 0.12 m.
This matches theory: 2 m per axis gives 2√2 ≈ 2.83 m.

## Interpretation (and its limits)

- **Fusion beats either sensor alone.** In this scenario the filter's RMSE
  (≈ 1 m) is below the raw fix error (≈ 2.8 m) and far below dead reckoning
  (≈ 41 m).
- **During the outage, error grows and the filter knows it.** The error at
  the end of the outage roughly triples. The reported σ grows with it, and
  mean NEES ≈ 4 shows that the growth in uncertainty is statistically honest.
  After fixes resume, the endpoint error returns to the no-outage level.
- **Dead-reckoning error is dominated by the initial velocity error.** With
  σ_v0 = 0.5 m/s, theory predicts ≈ 60 m per axis after 120 s, versus ≈ 4 m
  from accelerometer noise (see `estimation_math.md` §7). The measured
  endpoint error is consistent with this. This is a property of the chosen
  initialization, not of accelerometers in general.
- **Why the outage hurts the filter so little:** accelerometer noise is white
  and unbiased here, and the filter has a good velocity estimate when the
  outage starts. A real accelerometer bias (not modeled yet) would
  make outage drift grow like ½·b·t², and would make this filter
  overconfident. That is the next experiment to run before claiming
  anything about outage resilience.
- **A single run is not a result.** The seed-20261218 run shows dead
  reckoning at 15 m endpoint error, versus 71 m on average. Breaking that
  run down (endpoint error with only one error source active at a time):

  | Seed | Initial speed error | Starting guess only | Accel noise only | Both |
  | --- | ---: | ---: | ---: | ---: |
  | 20261218 | 0.198 m/s | 24.0 m | 11.0 m | 15.0 m |
  | 20261219 | 0.479 m/s | 54.9 m | 4.1 m | 55.5 m |
  | 20261220 | 0.570 m/s | 64.9 m | 2.9 m | 64.7 m |

  That seed drew an unusually small initial speed error (8th percentile;
  the mean over 200 seeds is 0.59 m/s). The accelerometer-noise drift
  happened to point partly opposite to the starting-guess drift, so the two
  partly cancelled (24 m and 11 m combined to 15 m, not 35 m). Errors add as
  vectors, so they can cancel as well as stack. Always report Monte Carlo
  statistics.

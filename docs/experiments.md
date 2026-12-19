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
- **Bias-estimating KF:** B1 plus a 2D accelerometer-bias state (used in the
  bias experiments below).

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

---

## Unmodeled accelerometer bias

**Question:** what happens when the accelerometer has a constant bias that
the filter does not model?

**Setup:** `configs/synthetic_outage.yaml`, plus a constant bias of magnitude
b ∈ {0, 0.01, 0.02, 0.05} m/s², pointing 30° from east toward north. The same
200 seeds are used at every level, so all levels see identical noise and only
the bias differs. The filter configuration is **unchanged**: its state is
still [p, v], and it is not told the bias (telling it would leak ground
truth).

```bash
.venv/bin/python -m aerotrace.experiments.bias_sweep --config configs/synthetic_outage.yaml \
    --bias 0 0.01 0.02 0.05 --trials 200
```

Outputs go to `results/bias_sweep/`: `sweep.json`, `ensemble.npz`,
`bias_timeseries.png` and `bias_summary.png`.

### Results (measured, 200 seeds per level, mean ± std across seeds)

Measured on 2026-12-19. Runs are deterministic: the command above reproduces
these numbers, and `sweep.json` records the git commit it was produced from.

| Bias (m/s²) | RMSE with fixes (m) | Velocity error at outage start (m/s) | Error at outage end (m) | Reported 1σ at outage end (m) | Mean NEES during outage | 95 % containment during outage |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 1.10 ± 0.18 | 0.043 | 2.08 ± 1.03 | 2.30 | 4.0 | 0.962 |
| 0.01 | 3.26 ± 0.27 | 0.208 | 12.18 ± 1.65 | 2.30 | 120 | 0.066 |
| 0.02 | 6.24 ± 0.28 | 0.411 | 24.22 ± 1.66 | 2.30 | 469 | 0.001 |
| 0.05 | 15.40 ± 0.29 | 1.025 | 60.48 ± 1.67 | 2.30 | 2914 | 0.000 |

"RMSE with fixes" is over timestamps outside the outage. Dead-reckoning
endpoint error rises from 71 ± 38 m (no bias) to 363 ± 59 m (b = 0.05).

### Findings

1. **The filter becomes severely overconfident.** Its reported 1σ at the end
   of the outage is 2.30 m at *every* bias level. In a linear Kalman filter,
   P depends only on the model and on *when* fixes arrive, not on their
   values, so the filter cannot notice anything is wrong. The actual error
   grows to 12–60 m. With b = 0.01 m/s² (about 1/1000 g), the true position
   lies inside the filter's 95 % region only 6.6 % of the time.

2. **The bias does damage even while fixes are available.** Mean NEES
   already rises well above 4 before the outage begins, and RMSE with fixes
   triples at b = 0.01. The filter trusts its accelerometer strongly (its
   steady-state velocity gain is only ≈ 0.004 per fix), so the bias builds
   up a hidden velocity error (0.21 m/s at b = 0.01) that position fixes
   correct only slowly. After the outage, errors settle at a higher level
   rather than returning to the bias-free one.

3. **The outage error is fully explained by three terms.** The error at the
   end of the outage is

   e(T) ≈ e_p(start) + e_v(start)·T + ½·b·T²,   T = 30 s

   computed per seed and then averaged. The prediction matches the
   measurement to within 0.1 m at every level (e.g. 60.51 m predicted vs
   60.48 m measured at b = 0.05). The hidden velocity error contributes
   *more* than the ½·b·T² term itself (about 31 m vs 22 m at b = 0.05).
   That is why ½·b·T² alone underestimates the error by roughly 2.7×.

**Implication:** a filter that does not model bias is not only less accurate
under bias; it is wrong about its own accuracy. The remedy is to estimate the
bias as part of the state, which is the next experiment.

---

## Bias-estimating filter vs. plain filter

**Question:** if the filter estimates the bias itself (state [p, v, b],
derivation in `estimation_math.md` §11), does it fix the overconfidence,
and what does it cost?

**Setup:** identical to the bias sweep above: same configs, same 200 seeds,
same bias levels. The same command runs all three estimators. The
bias-estimating filter starts with a bias guess of **0 ± 0.05 m/s²** per
axis, and is never told the true bias. Filter settings: `bias_initial_std`
= 0.05 m/s², `bias_rw_std` = 0 (constant bias, matching the simulator).

Additional outputs: `bias_comparison.png` (both filters side by side),
`bias_estimate.png` (how the bias estimate converges), and the updated
`bias_summary.png`.

### Results (measured, 200 seeds per level, mean ± std across seeds)

| Bias (m/s²) | Filter | Error at outage end (m) | Reported 1σ at outage end (m) | RMSE with fixes (m) | Mean NEES during outage | 95 % containment during outage |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | plain | **2.08 ± 1.03** | 2.30 | **1.10 ± 0.18** | 4.02 | 0.962 |
| 0 | bias-estimating | 7.85 ± 3.95 | 8.92 | 1.33 ± 0.19 | 3.91 | 0.959 |
| 0.01 | plain | 12.18 ± 1.65 | 2.30 | 3.26 ± 0.27 | 120 | 0.066 |
| 0.01 | bias-estimating | **7.85 ± 3.95** | 8.92 | **1.33 ± 0.19** | 3.91 | 0.959 |
| 0.02 | plain | 24.22 ± 1.66 | 2.30 | 6.24 ± 0.28 | 469 | 0.001 |
| 0.02 | bias-estimating | **7.86 ± 3.95** | 8.92 | **1.34 ± 0.19** | 3.92 | 0.958 |
| 0.05 | plain | 60.48 ± 1.67 | 2.30 | 15.40 ± 0.29 | 2914 | 0.000 |
| 0.05 | bias-estimating | **7.88 ± 3.97** | 8.92 | **1.35 ± 0.19** | 3.93 | 0.957 |

Bias estimate just before the outage (t = 39.99 s), as the mean over seeds
of the component along the true bias direction: −0.0002, 0.0097, 0.0196 and
0.0493 m/s² for true values 0, 0.01, 0.02 and 0.05, with reported 1σ =
0.0050 m/s². By t = 120 s the estimates are 0.0000, 0.0100, 0.0200 and
0.0500, with 1σ = 0.00066.

### Findings

1. **It stays honest at every bias level.** Mean NEES during the outage is
   3.91–3.93 (ideal 4), and the true position is inside its 95 % region
   95.7–95.9 % of the time. The plain filter's NEES rises to 2914.

2. **Its accuracy barely depends on the bias.** The error at the end of the
   outage is 7.85–7.88 m whether the bias is 0 or 0.05 m/s². This is
   expected for a linear filter: once the bias is learned, the estimation
   error depends on how *well* it was learned (residual ≈ 0.006 m/s² at
   the outage start), not on how *large* it is. The only trace of the true
   value is the prior's slight pull toward 0, e.g. 0.0493 instead of 0.05.

3. **It pays a price when there is no bias.** At b = 0 the plain filter is
   about 3.8× more accurate at the end of the outage (2.08 m vs 7.85 m).
   It is also slightly better with fixes (1.10 m vs 1.33 m). The
   bias-estimating filter has to allow for a bias it has only partly
   pinned down (1σ = 0.005 m/s² after 40 s of fixes), and that leftover
   uncertainty grows as ½·σ_b·T² during the outage. Crucially, it *reports*
   this honestly: its 1σ at the end of the outage is 8.92 m, against the
   plain filter's 2.30 m. Between b = 0 and b = 0.01 m/s² the plain filter
   stops being the more accurate one (the crossover was not measured more
   finely). Above that, the bias-estimating filter is more accurate *and*
   honest; below it, the plain filter is more accurate but only honest if
   the bias really is zero.

4. **The error decomposition still holds,** with the residual bias in place
   of the full bias: predicted ‖e_p + e_v·T + ½·(b − b̂)·T²‖ = 7.76–7.80 m,
   against 7.85–7.88 m measured.

5. **It is slightly underconfident early on.** For t ≈ 5–15 s the mean NEES
   dips to ≈ 2.7. The prior allows a bias of about 0.07 m/s² in magnitude
   (0.05 per axis), larger than any bias tested here, so the filter is more
   cautious than these particular scenarios need until it has learned the
   bias. When the true bias is drawn from the prior itself, the 6-state
   NEES averages 6 throughout (unit test). The dip is a prior-choice effect,
   not a modeling error.

**Limits.** The bias here is perfectly constant and the bias model is
matched (`bias_rw_std` = 0). A real bias drifts, which needs
`bias_rw_std > 0` and would add uncertainty growth even while fixes are
available. That case, and mismatched noise settings, are not yet tested.
The 30 s outage begins after 40 s of good fixes; a shorter learning period
would leave a larger residual bias.

---

## Drifting accelerometer bias

**Question:** the previous experiments used a perfectly constant bias. What
happens when the bias drifts over time, as real biases do?

**Setup:** `configs/synthetic_outage.yaml`. The bias starts at 0.02 m/s²
(30° from east) and drifts as a random walk with intensity
σ_rw ∈ {0, 0.001, 0.003, 0.01} m/s²/√s: after time T its spread is
σ_rw·√T, which is 0, 0.0055, 0.016 and 0.055 m/s² over the 30 s outage.
The same 200 seeds are used at every level. The walk's steps come from their
own random stream, so the white noise and fixes are identical across
levels. Three filters see the same data:

- **Plain KF:** state [p, v], no bias model.
- **Bias KF, constant model:** state [p, v, b] with `bias_rw_std = 0`.
- **Bias KF, drift model:** the same filter with `bias_rw_std = σ_rw`. It
  knows how fast the bias *can* wander, never its actual values.

```bash
.venv/bin/python -m aerotrace.experiments.drift_sweep --config configs/synthetic_outage.yaml \
    --drift 0 0.001 0.003 0.01 --trials 200
```

Outputs go to `results/drift_sweep/`: `sweep.json`, `ensemble.npz`,
`drift_comparison.png`, `drift_summary.png`, and `drift_tracking.png` (a
single-seed illustration, not a statistic).

### Results (measured, 200 seeds per level, mean ± std across seeds)

Measured on 2026-12-19. Runs are deterministic, and `sweep.json` records the
git commit.

| Drift σ_rw (m/s²/√s) | Filter | Error at outage end (m) | Reported 1σ at outage end (m) | RMSE with fixes (m) | Mean NEES during outage | 95 % containment during outage | Bias NEES at outage start (ideal 2) |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | plain | 24.22 ± 1.66 | 2.30 | 6.24 | 469 | 0.001 | — |
| 0 | bias, constant model | 7.86 ± 3.95 | 8.92 | 1.34 | 3.92 | 0.958 | 1.89 |
| 0 | bias, drift model | 7.86 ± 3.95 | 8.92 | 1.34 | 3.92 | 0.958 | 1.89 |
| 0.001 | plain | 24.54 ± 6.26 | 2.30 | 6.54 | 524 | 0.003 | — |
| 0.001 | bias, constant model | 8.72 ± 4.76 | 8.92 | 1.60 | 6.56 | 0.929 | 3.30 |
| 0.001 | bias, drift model | 8.72 ± 4.76 | 9.93 | 1.43 | 3.93 | 0.942 | 2.00 |
| 0.003 | plain | 30.71 ± 15.44 | 2.30 | 9.87 | 1069 | 0.024 | — |
| 0.003 | bias, constant model | 14.03 ± 7.37 | 8.92 | 2.89 | 28.1 | 0.754 | 13.6 |
| 0.003 | bias, drift model | 13.75 ± 7.12 | 15.49 | 1.54 | 3.97 | 0.951 | 2.00 |
| 0.01 | plain | 76.88 ± 41.77 | 2.30 | 27.81 | 7546 | 0.014 | — |
| 0.01 | bias, constant model | 39.08 ± 20.26 | 8.92 | 8.53 | 273 | 0.261 | 128 |
| 0.01 | bias, drift model | 32.42 ± 16.79 | 36.71 | 1.74 | 3.99 | 0.945 | 1.96 |

At σ_rw = 0 the two bias filters are the same filter, so their rows are
identical. That row also reproduces the constant-bias experiment at
b = 0.02 m/s².

### Findings

1. **A filter that assumes a constant bias becomes overconfident once the
   bias drifts.** Its mean NEES during the outage rises from 3.9 to 273 as
   drift increases, and its *bias* NEES reaches 128 (ideal 2). The cause:
   with `bias_rw_std = 0`, every fix shrinks its bias uncertainty and
   nothing ever grows it again. It soon believes it knows the bias almost
   exactly, gives new evidence almost no weight, and its estimate stops
   following the true bias (visible in `drift_tracking.png`). The damage
   continues even while fixes are available: its RMSE with fixes rises from
   1.34 m to 8.53 m, and its NEES keeps growing after the outage instead of
   recovering.

2. **Modeling the drift rate keeps the filter honest at every level.** Mean
   NEES during the outage is 3.92–3.99 and bias NEES is 1.89–2.00, against
   ideal values of 4 and 2. Because it expects the bias to wander, its bias
   uncertainty never collapses, so it keeps learning. Its RMSE with fixes
   stays at 1.34–1.74 m.

3. **No filter can prevent the error during the outage itself.** Once fixes
   stop, nothing observes the bias, and it keeps moving. At σ_rw = 0.01 the
   drift-model filter is still 32 m off at the end of the outage, only
   modestly better than the constant-model filter (39 m). The difference is
   in *honesty*: the drift-model filter reports 1σ = 36.7 m, while the
   constant-model filter reports 8.92 m at every drift level. A navigation
   system can act on a large but truthful uncertainty, for example by
   warning or by switching sensors. It cannot act on a small, false one.

4. **The plain filter is overconfident at every level,** as in the
   constant-bias experiment, and its errors grow with drift (77 m at the
   end of the outage at σ_rw = 0.01).

5. **The simulation check passes.** With the bias drawn from the prior and
   drifting at the filter's assumed rate, the 6-state NEES averages 6
   before, during and after an outage (unit test
   `test_matched_drift_model_is_consistent`). This verifies the bias
   random-walk process noise (`estimation_math.md` §11) inside a running
   filter, beyond the earlier check against numerical integration.

**Limits.** The drift-model filter is told the true drift intensity
(matched). In practice σ_rw must be estimated, for example from an Allan
variance analysis of the sensor, and getting it wrong in either direction
was not tested here. The simulated bias jumps at each 10 ms step, while the
filter models continuous drift; this difference is negligible at 100 Hz.
The drift is a pure random walk, with no temperature-dependent or
systematic component.

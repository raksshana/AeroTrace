# Experiments

Every section up to and including "3D outlier gating" is **synthetic**: a
simulated trajectory, simulated IMU readings, and synthetic GNSS-like
Cartesian position fixes. Those sections are not evidence about real
sensors, real GNSS, or real flight.

The sections after it use real EuRoC recordings, except **"MSCKF on
simulated flights"**, which is synthetic again (a simulated camera).
**"Real IMU data: EuRoC MH_01_easy"** and **"Second real flight: EuRoC
V1_01_easy"** use the real IMU; their position fixes are still synthetic
(generated from the dataset's reference trajectory), and they are evaluated
against that reference. **"Camera geometry check"** uses the real images
and no filter. **"MSCKF on real EuRoC data"** uses the real IMU and the
real images, and no position fixes at all.

## Scenarios

| Config | Description |
| --- | --- |
| `configs/default.yaml` | 120 s figure-eight (100 m × 50 m), 100 Hz accelerometer (σ = 0.05 m/s²), 1 Hz fixes (σ = 2 m per axis), no outages |
| `configs/synthetic_outage.yaml` | Identical, plus a fix outage over [40, 70) s (30 fixes removed) |

Both use a **matched** filter: the filter's assumed noise equals the
simulator's true noise. This is the idealized best case. Accelerometer bias,
outliers and real (unmatched) sensor noise are evaluated in later sections.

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

---

## Position-fix outliers and innovation gating

**Question:** how much do occasional grossly wrong position fixes hurt the
filter, and does classical innovation gating fix it?

**Outlier model (an assumption, not measured GNSS behavior):** each fix
independently, with probability p, gets an *extra* zero-mean Gaussian error
with per-axis std σ_o. Two sizes are tested: σ_o = 20 m (10× the nominal
2 m noise, easy to detect) and σ_o = 8 m (4×, harder). Real GNSS outliers,
for example from multipath, are often biased, correlated, and arrive in
bursts. This model captures none of that.

**Setup:** `configs/synthetic_outage.yaml` (including the 30 s outage),
p ∈ {0, 0.05, 0.1, 0.2}, the same 200 seeds at every level. Outlier draws
have their own random stream and the outlier sets are nested, so a lower p
uses a subset of the same outliers. Two filters are compared:

- **Plain KF:** applies every fix.
- **Gated KF:** rejects a fix when NIS > 13.82, the χ²₂ 99.9 % quantile
  (derivation in `estimation_math.md` §12).

Neither filter is told which fixes are outliers. The flags are used only to
score detection afterwards.

```bash
.venv/bin/python -m aerotrace.experiments.outlier_sweep --config configs/synthetic_outage.yaml \
    --prob 0 0.05 0.1 0.2 --outlier-std 20 --trials 200
.venv/bin/python -m aerotrace.experiments.outlier_sweep --config configs/synthetic_outage.yaml \
    --prob 0 0.05 0.1 0.2 --outlier-std 8 --trials 200
```

Outputs go to `results/outlier_sweep_std20/` and `results/outlier_sweep_std8/`.

### Results (measured, 200 seeds per level)

RMSE is summarized by its **median** and 95th percentile across seeds,
because the gated filter's distribution is heavy-tailed (see lockout,
below). NEES is the mean (honest = 4). Detection is the fraction of
received outliers that were *not* applied; false rejection is the fraction
of received good fixes that *were* rejected.

**σ_o = 20 m**

| p | Filter | RMSE median (m) | RMSE p95 (m) | Mean NEES | 95 % containment | Mean NIS, good fixes | Detection | False rejection |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | plain | 1.18 | 1.79 | 4.04 | 0.958 | 2.00 | — | 0 |
| 0 | gated | 1.18 | 1.81 | 4.07 | 0.957 | 1.98 | — | 0.0013 |
| 0.05 | plain | 2.46 | 4.66 | 15.8 | 0.641 | 3.07 | 0 | 0 |
| 0.05 | gated | 1.23 | 1.89 | 4.23 | 0.946 | 1.99 | 0.905 | 0.0014 |
| 0.1 | plain | 3.54 | 5.93 | 27.8 | 0.422 | 4.25 | 0 | 0 |
| 0.1 | gated | 1.27 | 1.89 | 4.24 | 0.944 | 2.00 | 0.920 | 0.0018 |
| 0.2 | plain | 4.92 | 8.36 | 51.3 | 0.236 | 6.48 | 0 | 0 |
| 0.2 | gated | 1.39 | 2.06 | 4.69 | 0.934 | 2.02 | 0.920 | 0.0059 |

**σ_o = 8 m**

| p | Filter | RMSE median (m) | RMSE p95 (m) | Mean NEES | 95 % containment | Mean NIS, good fixes | Detection | False rejection |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.05 | plain | 1.50 | 2.35 | 5.92 | 0.851 | 2.17 | 0 | 0 |
| 0.05 | gated | 1.25 | 1.87 | 4.31 | 0.942 | 2.00 | 0.630 | 0.0015 |
| 0.1 | plain | 1.79 | 2.84 | 7.90 | 0.742 | 2.37 | 0 | 0 |
| 0.1 | gated | 1.32 | 1.92 | 4.81 | 0.922 | 2.04 | 0.620 | 0.0062 |
| 0.2 | plain | 2.25 | 3.56 | 11.6 | 0.602 | 2.72 | 0 | 0 |
| 0.2 | gated | 1.49 | 2.32 | 5.50 | 0.889 | 2.12 | 0.618 | 0.0058 |

(The p = 0 row is identical for both outlier sizes.)

### Findings

1. **Unhandled outliers make the plain filter both less accurate and
   overconfident.** At σ_o = 20 m and p = 0.1 its median RMSE triples
   (1.18 → 3.54 m) and its mean NEES rises to 27.8. It treats every
   outlier as a trustworthy 2 m measurement.

2. **Gating removes almost all of the damage in typical runs.** At
   σ_o = 20 m the gated filter's median RMSE stays at 1.23–1.39 m for every
   p, and its NEES stays at 4.2–4.7. Detection is 90.5–92 %. This matches
   the expectation for this outlier model: an outlier is accepted only when
   its random size happens to fall inside the gate (below roughly 8 m),
   which for σ_o = 20 m happens about 8 % of the time. Those missed
   outliers are also the least harmful ones.

3. **Smaller outliers are harder to catch, but also less harmful.** At
   σ_o = 8 m, detection drops to about 62 %, because many outliers fall
   inside the gate. The gated filter still beats the plain filter in
   median RMSE (e.g. 1.32 vs 1.79 m at p = 0.1) and stays much closer to
   honest (NEES 4.3–5.5 vs 5.9–11.6). The accepted small outliers make it
   mildly overconfident.

4. **The false-rejection rate is close to the design value when there are
   no outliers, and rises with them.** At p = 0 it is 0.13 % (design 0.1 %),
   and the mean NIS of good fixes is 1.98 (honest 2): the gate is
   calibrated. With frequent outliers it rises to about 0.6 %, mainly
   because of the lockout runs below.

5. **The gate widens correctly after the outage.** The first *good* fix
   after the 30 s outage was applied in 99–100 % of runs. The exceptions
   are the lockout runs.

6. **Rare but severe failure: gate lockout.** In 1 of 200 runs at
   σ_o = 20 m, p = 0.2, and 1 of 200 at σ_o = 8 m, p = 0.1 (the same run
   also fails at p = 0.2), the gated filter diverged: RMSE 50.5 m and
   91.6 m respectively, while the plain filter on the same runs scored
   4.0 m and 2.3 m. Both runs follow the same sequence:
   - an outlier was accepted very early (t ≈ 4–11 s), while the filter's
     uncertainty was still large;
   - it pulled the velocity estimate off;
   - every later good fix looked inconsistent and was rejected (62 and 74
     consecutive good fixes, to the end of the run).

   This is the classic failure mode of hard gating. It is why the mean
   RMSE (e.g. 1.82 ± 6.39 m at σ_o = 8 m, p = 0.1) looks much worse than
   the median (1.32 m). The rate here is about 0.5 % of runs at the
   higher outlier rates, but it rests on very few events, so treat it as
   "rare but real", not as a precise rate.

**Mitigations** are compared in the next section ("Gate lockout:
recovery vs. Huber down-weighting").

**Limits.** Independent Gaussian outliers only: no bias, no bursts, no
correlation with motion or environment. A single fixed gate probability
(0.999). The gate is Python-only; the C++ port does not include it yet.

## Gate lockout: recovery vs. Huber down-weighting

**Question.** Can the gate's rare lockout be removed without losing its
outlier protection?

**Command.**

```bash
.venv/bin/python -m aerotrace.experiments.lockout_study --trials 200
```

**Remedies compared** (math in `estimation_math.md` §13):

* **Gated KF + recovery (N)**: hard gate; after N consecutive fixes fail
  it, reset P to the start-up covariance P0 and apply the fix. N = 3, 5, 10.
* **Huber KF**: no gate; every fix applied with weight
  `w = min(1, k / sqrt(NIS))`, k = 2.45 (`huber_prob` 0.95).

Two remedies discussed earlier were deliberately not built. "Inflate P a
little on every rejection" is a gentler version of recovery (same idea,
another dial). "No gating during start-up" only covers early lockouts.

**What lockout actually is (measured, not assumed).** Inspecting the two
lockout runs from the outlier sweep fix by fix showed that a single bad
fix was not the cause. Two or more outliers were accepted close together
early in the run (gate NIS 8.6–11.5, just under 13.8). That left a
velocity error of about 1 m/s with a confident velocity covariance
(σ_v ≈ 0.2 m/s). The position error then grew about 1.1–1.3 m/s, faster
than the gate widened. Consistent with this, a single injected outlier of
8–25 m never caused lockout (0 of 1,600 tries), while bursts did.

**Stress test.** `configs/default.yaml` (no outage). In each of 200 seeds,
the same offset vector of 8 m (random direction, own RNG stream) is added
to 5, or to 10, consecutive fixes starting at t = 5 s. Bursts imitate
persistent multipath. Magnitude, start and length are assumptions; the
same burst at t = 20 s caused no lockouts in a probe of 100 seeds, so the
test targets the early, velocity-uncertain phase. *Locked out* = final
error > 10 m. *Recovered* = error stays < 5 m for the rest of the run.

**Normal conditions.** The independent-outlier sweep from the previous
section (`synthetic_outage.yaml`, 30 s outage), all six filters, same
seeds.

### Results (measured, 200 seeds per case)

Stress test, burst of 5 (RMSE median / 95th percentile / max, m):

| Filter | Locked out | Recovery time med / p95 (s) | RMSE med / p95 / max | Resets per run |
|---|---|---|---|---|
| Plain KF | 0 % | 3 / 5 | 2.07 / 2.45 / 2.7 | – |
| Gated KF | **34.5 %** | 5 / 10 (recovered runs) | 2.52 / **85.1** / 100.7 | – |
| Recovery N=3 | 0 % | 5 / 8 | 2.35 / 3.00 / 3.5 | 0.56 |
| Recovery N=5 | 0 % | 7 / 11 | 2.50 / 3.75 / 4.7 | 0.41 |
| Recovery N=10 | 3.5 % | 7 / 25 | 2.52 / 14.6 / 21.4 | 0.92 |
| Huber KF | 0 % | 4 / 7 | 2.15 / 2.61 / 2.9 | – |

Stress test, burst of 10 (longer than N = 3 and 5, so the reset fires on
outliers):

| Filter | Locked out | Recovery time med / p95 (s) | RMSE med / p95 / max |
|---|---|---|---|
| Plain KF | 0 % | 5 / 7 | 3.13 / 3.52 / 3.8 |
| Gated KF | **79.0 %** | 9 / 21 (recovered runs) | 47.8 / 60.4 / 71.0 |
| Recovery N=3 | 0 % | 5 / 8 | 3.22 / 3.77 / 4.1 |
| Recovery N=5 | 0 % | 7 / 11 | 3.67 / 4.47 / 4.8 |
| Recovery N=10 | 0 % | 13 / 20 | 4.95 / 6.28 / 9.2 |
| Huber KF | 0 % | 7 / 9 | 3.28 / 3.83 / 4.4 |

Normal conditions, σ_o = 20 m (median RMSE m / 95th-pct RMSE m / max RMSE m
/ mean NEES / mean weight given to outliers):

| Filter | p = 0.05 | p = 0.1 | p = 0.2 |
|---|---|---|---|
| Plain KF | 2.46 / 4.66 / 5.9 / 15.8 / 1 | 3.54 / 5.93 / 7.9 / 27.8 / 1 | 4.92 / 8.36 / 10.2 / 51.3 / 1 |
| Gated KF | 1.23 / 1.89 / 2.6 / 4.23 / 0.10 | 1.27 / 1.89 / 2.8 / 4.24 / 0.08 | 1.39 / 2.06 / **50.5** / 4.69 / 0.08 |
| Recovery N=3 | 1.23 / 1.89 / 2.6 / 4.23 / 0.10 | 1.30 / 2.91 / 8.3 / 4.98 / 0.09 | 1.67 / **6.38** / 12.7 / **8.30** / 0.11 |
| Recovery N=5 | 1.23 / 1.89 / 2.6 / 4.23 / 0.10 | 1.27 / 1.89 / 2.8 / 4.24 / 0.08 | 1.40 / 2.24 / **4.8** / 4.60 / 0.08 |
| Recovery N=10 | 1.23 / 1.89 / 2.6 / 4.23 / 0.10 | 1.27 / 1.89 / 2.8 / 4.24 / 0.08 | 1.39 / 2.06 / 6.8 / 4.49 / 0.08 |
| Huber KF | 1.33 / 1.99 / 2.6 / 4.59 / 0.31 | 1.49 / 2.27 / 3.1 / 5.21 / 0.30 | 1.81 / 2.88 / 4.2 / 6.74 / 0.30 |

Normal conditions, σ_o = 8 m, p = 0.2 (same columns): Gated 1.49 / 2.32 /
**91.6** / 5.50 / 0.38; Recovery N=3 1.58 / 2.77 / 6.2 / 5.77 / 0.40;
Recovery N=5 1.49 / 2.32 / 4.7 / 5.31 / 0.39; Recovery N=10 1.49 / 2.32 /
9.2 / 5.34 / 0.38; Huber 1.64 / 2.49 / 3.3 / 6.04 / 0.61. With no outliers
(p = 0), every filter scores median RMSE 1.17–1.18 m and NEES 4.04–4.07.
Full tables: `results/lockout_study/*.json`.

### Findings

1. **Both remedies remove lockout on the stress test.** The plain gate
   locked out in 34.5 % (5-fix burst) and 79 % (10-fix burst) of runs;
   recovery with N = 3 or 5, and Huber, in 0 %. N = 10 waits too long:
   3.5 % still locked out on the short burst, and on the long burst it
   recovers slowest (median 13 s).

2. **Huber wins the stress test.** It recovers fastest and comes
   closest to the plain filter (median 2.15 against 2.07 m), because good
   fixes keep pulling it back from the first second.

3. **Huber pays for that in normal conditions.** It never ignores an
   outlier: a 20 m outlier gets about 30 % weight (8 m: about 60 %)
   against about 8 % for the gate. Its median RMSE at σ_o = 20 m,
   p = 0.2 is 1.81 m against 1.39–1.40 m, and its NEES is 6.7 against 4.6
   (it becomes overconfident). On the other hand, it has the smallest
   worst case of any filter in normal conditions (max RMSE 4.2 m and
   3.3 m).

4. **N = 3 is trigger-happy.** At p = 0.2, three outliers in a row happen
   by chance (0.2³ = 0.8 % per window, about 0.8 resets per run at
   σ_o = 20 m). The reset then fires on an outlier, which makes the
   95th-percentile RMSE three times worse than the plain gate (6.38 against
   2.06 m) and NEES 8.3.

5. **N = 5 is the best balance measured.** On the stress test it escapes
   every lockout. In normal conditions it is identical to the plain gate
   whenever the gate does not lock out (resets: 0–0.04 per run), and it
   removes both real lockouts from the outlier sweep (worst-case RMSE
   50.5 → 4.8 m and 91.6 → 4.7 m). The cost is slower escape than Huber
   (median 7 s against 4 s).

**Verdict.** On this simulator, **gated KF + recovery with N = 5** keeps
the gate's full outlier protection and removes lockout. **Huber** is the
more robust choice if worst-case behaviour matters more than typical
accuracy, or if outliers come in bursts much longer than N. Neither
dominates on every measure.

**Limits.**

* N = 5 was chosen from three values on this simulator, so it is tuned to
  these assumptions. Real outlier statistics (rate, size, burst length)
  could move the best N.
* A single Huber threshold (k = 2.45) and one-pass reweighting were
  tested.
* The bursts are synthetic (one constant offset, 8 m, at t = 5 s). Lockout
  depends on timing: the same burst at t = 20 s caused none in a probe.
* *Locked out* (> 10 m at the end) and *recovered* (< 5 m to the end) are
  chosen thresholds.
* Stress-test NEES exceeds 4 for every filter, including the plain one,
  because the burst itself is a bias no filter models.
* All of this is Python-only; the C++ port does not include gating yet.

## 3D simulator preview: IMU-only drift

**Question.** How fast does pure inertial (IMU-only) navigation drift in
3D with realistic sensor noise? This motivates the 3D filter. No filter is
involved yet.

**Command.**

```bash
.venv/bin/python -m aerotrace.experiments.run_sim3d --config configs/sim3d_default.yaml --trials 30
```

**Setup.**

* `sim3d_default.yaml`: figure-eight with altitude changes, roll ±17°,
  pitch ±8.6°, yaw turning about one full turn in 120 s.
* IMU at 200 Hz with EuRoC-like noise and no biases.
* Strapdown integration (§15 of `estimation_math.md`) with no position
  fixes.
* Two starting conditions, on the same 30 seeds:
  * **true start**: an idealization that isolates the effect of IMU noise;
  * **realistic start**: initial errors of 2 m, 0.5 m/s and 0.035 rad
    (about 2°) per axis.

### Results (measured, 30 seeds; median [5th, 95th percentile] position error)

| Time | Noise only, true start | Noise + realistic start |
|---|---|---|
| 10 s | 0.13 m [0.08, 0.28] | 20 m [3.4, 34] |
| 30 s | 2.0 m [0.67, 4.0] | 171 m [41, 323] |
| 60 s | 11.8 m [4.4, 25.9] | 681 m [153, 1264] |
| 120 s | 69 m [14, 132] | 2725 m [613, 5011] |

### Findings

1. **IMU-only navigation is unusable beyond seconds to tens of seconds,**
   even with no bias at all. With a perfect start, gyro noise alone tilts
   the attitude estimate as a random walk, and the resulting gravity leak
   grows the position error roughly as t^2.5 (69 m after 2 minutes).

2. **The initial attitude error dominates everything.** A ~2° tilt error
   leaks about g·0.035 ≈ 0.34 m/s² of gravity into the horizontal
   acceleration from the first instant, so the error grows as ½·0.34·t²:
   2.7 km after 2 minutes. This is 40× worse than the noise-only case.

3. **Consequence for the 3D filter.** It must estimate orientation
   (especially tilt), not just position and velocity, and it must correct
   orientation using position fixes. Tilt is observable from position fixes
   only while the vehicle is moving and accelerating: the same effect as
   bias observability in 2D.

**Limits.** Synthetic, smooth motion; no biases (they would make drift
worse); 30 seeds; constant gravity; no Earth rotation.

## 3D error-state Kalman filter

**Question.** Does the 3D ESKF (§16 of `estimation_math.md`) estimate
position, velocity, orientation and IMU biases accurately from IMU + 1 Hz
position fixes, and is it honest about its uncertainty?

**Commands.**

```bash
.venv/bin/python -m aerotrace.experiments.run_eskf3d --config configs/sim3d_default.yaml --trials 50
.venv/bin/python -m aerotrace.experiments.run_eskf3d --config configs/sim3d_bias_outage.yaml --trials 50
```

**Setup.** Same 3D flight as the simulator preview, 200 Hz IMU (EuRoC-like
noise), 1 Hz fixes (2 m horizontal, 3 m vertical), realistic initial errors
(2 m, 0.5 m/s, ~2° per axis, biases unknown). Matched filter. Two
scenarios on the same 50 seeds:

* **nominal**: no IMU biases, fixes throughout;
* **biases + outage**: constant accelerometer bias [0.04, −0.03, 0.02] m/s²
  and gyro bias [0.003, −0.002, 0.0025] rad/s (~0.17°/s), plus a 30 s
  fix outage at 40–70 s.

Tilt and heading RMSE skip the first 20 s, while the filter converges
from its initial errors.

### Results (measured, 50 seeds; median [5th, 95th percentile] across seeds)

| Metric | Nominal | Biases + outage |
|---|---|---|
| Position RMSE (m) | 2.18 [1.96, 2.73] | 11.8 [5.4, 24.2] (outage dominates) |
| Velocity RMSE (m/s) | 0.57 [0.48, 0.78] | 1.07 [0.71, 1.79] |
| Tilt RMSE after 20 s (deg) | 0.33 [0.22, 0.50] | 0.48 [0.30, 0.73] |
| Heading RMSE after 20 s (deg) | 2.3 [1.4, 4.1] | 3.6 [2.2, 7.1] |
| Mean NEES, 15 states (honest 15) | 14.0 [9.8, 23.2], mean 15.2 | 17.0 [10.8, 31.4], mean 18.1 |
| Mean NEES, pos/vel/att (honest 9) | 7.8 [5.9, 11.4] | 8.4 [5.8, 12.2] |
| 3D position inside 95 % region | 0.967, mean 0.955 | 0.967, mean 0.944 |
| Mean NIS (honest 3) | 2.94 [2.59, 3.28] | 2.99 [2.59, 3.37] |
| Error at outage end / filter's own σ (m) | – | 46.5 [14.6, 94.1] / 56.5 |
| Final accel-bias error (m/s²) | 0.011 | 0.011 (true bias magnitude 0.054) |
| Final gyro-bias error (deg/s) | 0.010 | 0.012 (true bias magnitude 0.25 deg/s) |
| IMU-only strapdown, final error (m) | 2606 [613, 5126] | 6606 [3267, 9887] |

### Findings

1. **The ESKF works.** Position stays at about 2 m (the fix noise level),
   where IMU-only navigation reaches kilometres. The initial ~2–3° tilt
   error is corrected to about 0.3° within the first minute.

2. **It is honest in the nominal case.** Mean NEES is 15.2 against 15, NIS
   is 2.94 against 3, and 95 % containment is 0.955. The dashed σ lines in
   `eskf3d_summary.png` track the actual errors.

3. **Heading is the hardest state, as theory predicts.** Heading error is
   about 7× the tilt error, and it grows during stretches with little
   horizontal acceleration (around 20–35 s). That is when heading is
   weakly observable (§16). The filter knows this: its heading σ rises at
   the same time.

4. **Biases are learned.** The gyro bias is recovered to about
   0.01°/s (about 5 % of its size) and the accelerometer bias to about
   0.01 m/s² (about 20 %) by the end. The accelerometer bias is the
   slowest, because it separates from tilt only when the attitude changes.

5. **Outages are handled honestly.** Over the 30 s outage, position
   error grows to a median of 47 m, while the filter's own 3D σ is 57 m.
   The filter reconverges within a few fixes after the outage.

6. **Mildly overconfident with biases.** In the biases + outage scenario,
   mean NEES is 18.1, about 20 % above honest, while position containment
   (0.944) and NIS (2.99) remain on target. The excess comes mostly from
   the bias and heading states early in the run. A likely contributor is
   linearization while the biases and heading are still poorly known. This
   is noted, not tuned away.

**Limits.**

* Synthetic, smooth motion.
* Matched noise models (the filter knows the true noise levels).
* Constant biases in the second scenario; the drifting-bias model exists
  in the simulator but is not exercised here.
* 50 seeds per scenario.
* No outliers or gating in 3D yet.
* Python only.

## 3D outlier gating and lockout recovery

**Question.** Do the 2D robustness results carry over to the 3D ESKF? Does
a χ²₃ gate protect against outliers, and which lockout recovery works?

**Command.**

```bash
.venv/bin/python -m aerotrace.experiments.lockout_study3d --trials 100
```

**Setup.** Same design as the 2D lockout study (math in
`estimation_math.md` §17). The same 100 seeds are used for every filter.

* **Stress test:** `sim3d_default.yaml` (120 s). Each seed gets one
  horizontal offset applied to consecutive fixes:
  * 5 fixes × 12 m, starting at t = 5 s;
  * 10 fixes × 8 m, starting at t = 5 s;
  * 5 fixes × 8 m, starting at t = 20 s;
  * 10 fixes × 8 m, starting at t = 20 s.
* **Normal conditions:** `sim3d_bias_outage.yaml` (IMU biases plus a 30 s
  outage), with independent outliers at p = 0 to 0.2 and σ_o = 20 m or 8 m.
* **Filters:**
  * plain ESKF;
  * gated ESKF (gate at 0.999, threshold 16.27);
  * suspend-mode recovery with N = 3, 5 and 10;
  * Huber ESKF: no gate; fixes beyond k = √χ²₃(0.95) = 2.80 σ get weight
    k / √NIS (results in the Huber subsection below);
  * in the stress test only, the 2D-style full covariance reset (N = 5).
* **Definitions:** *locked out* = final error > 10 m.

### Results (measured, 100 seeds)

Stress test, percentage of runs locked out:

| Burst | Plain ESKF | Gated | Suspend N=3 | Suspend N=5 | Suspend N=10 | Reset P, N=5 |
|---|---|---|---|---|---|---|
| 5 × 12 m @ 5 s | 0 | **43** | 0 | 0 | 9 | **59** |
| 10 × 8 m @ 5 s | 0 | 11 | 0 | 0 | 0 | 12 |
| 5 × 8 m @ 20 s | 0 | 4 | 0 | 0 | 0 | **45** |
| 10 × 8 m @ 20 s | 0 | 4 | 0 | 0 | 0 | 11 |

In the worst case (5 × 12 m), median / 95th-percentile RMSE was:

| Filter | Median / p95 RMSE |
|---|---|
| Plain | 4.2 / 4.9 m |
| Gated | 10.6 / 9225 m |
| Suspend N = 5 | 6.5 / 9.8 m |
| Reset P | 400 / 1585 m |

Normal conditions, σ_o = 20 m (median RMSE / 95th-pct RMSE / max RMSE in m;
mean NEES, honest 15; fraction of outliers applied; good fixes rejected):

| Filter | p = 0.05 | p = 0.2 |
|---|---|---|
| Plain ESKF | 21.8 / 51 / 79; NEES 104 | 43.8 / 120 / 200; NEES 880 |
| Gated | 12.0 / 24 / 61; NEES 25; 5.2 %; 1.9 % | 16.2 / 72 / **376**; NEES 70; 4.8 %; **8.4 %** |
| Suspend N=3 | 11.8 / 23 / 27; NEES 20 | 15.8 / 44 / 125; NEES 79; 10.6 %; 1.4 % |
| Suspend N=5 | 11.8 / 23 / 27; NEES 21; 5.4 %; 0.4 % | 15.6 / **32** / **117**; NEES 60; 5.9 %; 2.0 % |
| Suspend N=10 | 12.0 / 23 / 27; NEES 23 | 15.8 / 32 / 106; NEES 45; 6.3 %; 3.5 % |

Normal conditions, σ_o = 8 m, p = 0.1:

| Filter | Max RMSE | Mean NEES |
|---|---|---|
| Gated | **5710 m** (real lockouts under ordinary outliers) | 7891 |
| Suspend N = 5 | 81 m | 24 |

With no outliers (p = 0), every filter scores median RMSE 11.5 m (the
outage dominates), NEES about 17, and wrongly rejects 0.09 % of good fixes
(design 0.1 %). Full tables: `results/lockout_study3d/*.json`.

### Findings

1. **Gating is essential in 3D.** Without it, 20 m outliers at 10–20 %
   make the ESKF 2.5–4× less accurate, and wildly overconfident (NEES
   350–880). The gate applies only about 5 % of 20 m outliers.

2. **Lockout is worse in 3D than in 2D.** The plain gate locked out in
   4–43 % of stress runs and even in *normal* conditions (8 m outliers at
   10 %: worst run 5.7 km). Accepted outliers corrupt attitude and biases,
   and the gravity leak then drives the estimate away faster than the gate
   widens.

3. **The 2D recovery (reset P) is harmful in 3D.** It is worse than doing
   nothing in every stress case (e.g. 59 % vs 43 % locked), for the two
   reasons in `estimation_math.md` §17.

4. **Suspend-the-gate recovery with N = 5 is the best balance measured**,
   the same N as in 2D:
   * 0 % lockout in every stress case;
   * the same typical accuracy as the gate;
   * much better bad runs: 95th-percentile RMSE 32 vs 72 m, and worst run
     117 vs 376 m;
   * far fewer wrongly rejected good fixes (2.0 % vs 8.4 % at p = 0.2).

   N = 3 is trigger-happy at high outlier rates: 2.8 suspensions per run,
   10.6 % of outliers applied, NEES 79. N = 10 reacts too late: 9 % lockout
   on the hardest burst.

5. **Honesty is not fully restored in 3D, unlike 2D.** With frequent
   outliers, even the best filter's NEES rises well above 15 (21 at
   p = 0.05 and 60 at p = 0.2, σ_o = 20 m). The few outliers that pass the
   gate (about 5 %) do lasting damage to the attitude and bias states,
   which the filter does not account for. A gate alone cannot fix this.
   Huber weighting was then tested (next subsection) and does not fix it
   either. Remaining candidates, not implemented: inflating the covariance
   after suspicious fixes, or a tighter gate on the bias and attitude
   states.

### Huber down-weighting in 3D

**Question.** Does soft weighting (the 2D Huber filter, math in
`estimation_math.md` §17) avoid lockout in 3D and restore honesty?

Same seeds and data as above (the rows for the other filters are
bit-identical to the run without Huber).

**Stress test.** Huber locked out in **0 %** of runs in all four burst
cases and recovered in 100 %. Its accuracy matched the plain ESKF: worst
case (5 × 12 m @ 5 s) median / p95 / max RMSE 4.2 / 5.0 / 5.4 m, vs.
6.5 / 9.8 / 11.2 m for suspend N = 5.

**Normal conditions** (median / p95 / max RMSE in m; mean NEES, honest 15;
fraction of 95 % confidence regions that contain the truth, ideal 0.95;
mean weight given to outliers):

| σ_o, p | Gated | Suspend N = 5 | Huber |
|---|---|---|---|
| 20 m, 0.05 | 12.0 / 24 / 61; NEES 25; 0.93; 0.05 | 11.8 / 23 / 27; NEES 21; 0.94; 0.05 | 13.0 / 26 / 36; NEES 23; 0.91; 0.31 |
| 20 m, 0.2 | 16.2 / 72 / 376; NEES 70; 0.88; 0.05 | **15.6 / 32** / 117; NEES 60; **0.91**; 0.06 | 21.4 / 47 / **93**; NEES **55**; 0.71; 0.30 |
| 8 m, 0.1 | 13.6 / 39 / 5710; NEES 7891; 0.88 | 13.6 / 29 / 81; NEES 24; 0.90 | 13.8 / 29 / **49**; NEES **23**; 0.88 |
| 8 m, 0.2 | 16.8 / 239 / 5656; NEES 12521; 0.79 | **16.3** / 37 / 111; NEES 36; **0.84** | 17.4 / 37 / **55**; NEES **32**; 0.79 |

With no outliers, Huber gives 11.6 m median RMSE and NEES 16.9 (gate:
11.5 m, 17.1); it down-weights about 5 % of good fixes by design, mean
weight 0.995.

**Findings.**

1. **Huber cannot lock out**, since it never discards a fix, and needs no
   recovery logic. On bursts it is the most accurate robust filter.
2. **It lets more of each outlier through.** A 20 m outlier keeps about
   30 % weight (an 8 m one about 63 %), whereas the gate removes about
   95 % of 20 m outliers outright. With frequent large outliers this costs
   typical accuracy: 21.4 vs 15.6 m median at p = 0.2.
3. **It has the best worst cases** (max RMSE 93 vs 117 m; 55 vs 111 m),
   because no single decision can go badly wrong.
4. **It does not restore honesty.** Mean NEES is similar (55 vs 60) but its
   95 % regions contain the truth only 71 % of the time at p = 0.2 (suspend:
   91 %). Each down-weighted outlier still shrinks P as if it carried real
   information, while it actually pulls the state in a biased direction.
5. **Verdict:** suspend N = 5 remains the default for frequent outliers;
   Huber is the simpler option when bursts, not frequent outliers, are the
   main threat. A hybrid (Huber inside the gate, gate + suspend outside)
   is untested.

**Limits.**

* Synthetic data.
* Independent Gaussian outliers in normal conditions; horizontal-only
  bursts in the stress test.
* One gate probability.
* N chosen from three values on this simulator.
* *Locked out* and *recovered* are threshold choices.
* Python only.


## Real IMU data: EuRoC MH_01_easy

**Question.** Does the 3D ESKF work on a real, recorded IMU, and does it
stay honest? Also: are the datasheet noise values right for a flying
multirotor?

**Commands.**

```bash
.venv/bin/python -m aerotrace.experiments.run_euroc --config configs/euroc_mh01.yaml --trials 50
.venv/bin/python -m aerotrace.experiments.run_euroc --config configs/euroc_mh01_outage.yaml --trials 50
```

**Setup** (math in `estimation_math.md` §18; data in `data/README.md`).

* **Real:** the ADIS16448 IMU at 200 Hz, from EuRoC MH_01_easy (Machine Hall,
  indoor multirotor flight). The run covers 154 s, from the end of an at-rest
  period to the end of the reference.
* **Synthetic:**
  * position fixes at 1 Hz: the reference position plus N(0, 1 m)
    horizontally and N(0, 1.5 m) vertically. This is *not* real GNSS, and
    the dataset has none;
  * the initial position error (σ = 1 m);
  * the heading-aid error (σ = 2°).
* **Evaluation:** against the dataset's reference trajectory, an offline
  fusion of laser-tracker positions with the IMU, resampled to the IMU
  timestamps.
* **Start-up:**
  * static alignment over 8 s of rest gives tilt and gyro bias, from the IMU
    only;
  * the accelerometer bias starts at 0 with σ = 0.2 m/s²;
  * the gyro bias prior is σ = 0.003 rad/s.
* **Filter:** datasheet noise from `imu0/sensor.yaml`, with the white-noise
  stds scaled by k = 1, 2, 4, 8 or 16. The k is chosen by NIS alone.
* **Seeds:** 50. The real IMU is identical in every seed; only the synthetic
  parts change.

**Data checks before use** (also asserted in tests):

* timestamps strictly increasing, 5 ms apart (jitter ±0.3 µs), no gaps, no
  non-finite values;
* only 78 % of reference timestamps fall exactly on IMU samples, so the
  reference is interpolated;
* `q_RS` is body → world: the bias-corrected specific force rotated into R,
  minus the reference acceleration, averages `[0.001, 0.000, 9.809]` m/s²
  (the conjugate convention gives nonsense);
* gyro integration matches the reference attitude to 0.1° per second
  (median).

### Results (measured, 50 seeds; median across seeds)

Noise tuning (NIS and NEES honest values: 3 and 9; "in95" = fraction of
time the true position lies inside the filter's 95 % region):

| Noise × datasheet | Pooled NIS | NEES (9) | in95 | Position RMSE | Heading RMSE | Gyro-bias error |
|---|---|---|---|---|---|---|
| 1 | 3.55 | **30.7** | 0.84 | 1.48 m | 14.5° | 0.12 °/s |
| 2 | 3.41 | 23.2 | 0.87 | 1.43 m | 14.2° | 0.12 °/s |
| 4 | 3.19 | 14.1 | 0.92 | 1.38 m | 11.7° | 0.10 °/s |
| **8 (NIS-tuned)** | **2.97** | **8.3** | **0.95** | **1.35 m** | 7.2° | 0.07 °/s |
| 16 | 2.82 | 5.8 | 0.97 | 1.37 m | 4.6° | 0.04 °/s |

Other measurements:

* **Fixes alone** would give an error of √(1² + 1² + 1.5²) = 2.06 m RMS. The
  filter gives 1.35 m.
* **Tilt RMSE:** 0.71°. The initial tilt error from alignment was 0.88°, as
  predicted from the accelerometer bias (`|b⊥|/g`).
* **Final accelerometer-bias error:** 0.013 m/s², against a reference bias
  of 0.14 m/s².
* **Static alignment:** the gyro bias came out as (−0.00331, 0.02085,
  0.07980) rad/s, against a reference of (−0.00318, 0.02127, 0.07849). The
  largest component is 4.5 °/s.
* **IMU-only strapdown**, from the aligned start: 2.3 m after 10 s, 21 m
  after 30 s, 225 m after 60 s, and 4.9 km at the end.
* **20 s fix outage** (run time 50–70 s, speeds up to about 2 m/s): error at
  the end of the outage 38 m [17, 69] (5th–95th percentile across seeds),
  against the filter's own 1σ of 32 m. NEES stays at 8.7. Over the whole
  run, position RMSE is 6.6 m.

### Findings

1. **The filter works on real data.** With 1 m synthetic fixes it tracks
   the real flight at 1.35 m RMSE, better than the fixes alone. It learns the
   real gyro and accelerometer biases, matching the dataset's own estimates
   (figure `euroc_overview.png`).

2. **Datasheet noise makes the filter overconfident on a flying
   multirotor.** NEES is 31, against an honest 9. Motor vibration adds noise
   that a bench datasheet does not include. At rest, with the motors
   spinning, the accelerometer std was already 1.5–2× the datasheet value.

3. **Tuning by NIS alone, with no reference, gave an honest filter.** NIS
   picked ×8. The reference then confirmed NEES 8.3 against 9, and 95 %
   containment of 0.95. NIS is a weak tuning signal here, though: it moves
   only from 3.55 to 2.82 across a 16× noise range, because the fix noise
   dominates `S`.

4. **Heading is the weakest state (7° RMSE), and the filter knows it.** The
   heading error grows when the drone moves slowly and shrinks during
   accelerations, and the filter's own heading σ follows it (figure
   `euroc_errors.png`). With no magnetometer, heading is only observable
   through horizontal acceleration, which this slow indoor flight provides
   little of, seen through 1 m-noise fixes.

5. **Outages on a real IMU.** In 20 s without fixes the error grows to
   about 38 m. This is mostly gravity leaking through the residual tilt
   error: 0.8° of tilt leaks 0.14 m/s², which is about 27 m in 20 s. The
   filter's predicted uncertainty grows at the same rate.

6. **Aligned strapdown drifts much more slowly at first (21 m in 30 s) than
   the outage error would suggest.** At rest, alignment folds the
   accelerometer bias into the tilt, so the two largely cancel until the
   vehicle rotates. They stop cancelling after that: strapdown reaches 225 m
   at 60 s.

**Limits.**

* One sequence; the noise scale was tuned and evaluated on the same data.
  The next section checks a second sequence.
* Fixes are synthetic: white, independent and unbiased. Real GNSS errors
  are correlated in time, and indoor flight has no GNSS at all.
* The reference is itself an estimate; its biases especially are not ground
  truth.
* A single scale factor applies to both accelerometer and gyro white noise;
  the bias random walks keep their datasheet values.
* The heading aid is modelled (reference plus noise), not a real sensor.
* Gravity is fixed at 9.81 m/s². The value measured here is 9.809.

## Second real flight: EuRoC V1_01_easy

**Question.** Do the settings chosen on MH_01 carry over to a flight they
were not tuned on?

**Commands.**

```bash
.venv/bin/python -m aerotrace.experiments.run_euroc --config configs/euroc_v101.yaml --trials 50
.venv/bin/python -m aerotrace.experiments.euroc_reference_check \
    --configs configs/euroc_mh01.yaml configs/euroc_v101.yaml --trials 10
```

**Setup.** The filter section of `configs/euroc_v101.yaml` is identical to
MH_01's (a test asserts this). V1_01 was recorded with the same ADIS16448,
in a different room (Vicon Room 1, motion-capture reference instead of a
laser tracker); the run covers 140 s. Only the dataset section differs:

* **Short, vibrating rest.** The MAV rests only for the first ~3.8 s
  (reference speed < 2 cm/s), with its motors already running. At rest the
  accelerometer std is 0.33 m/s² (MH_01: 0.06) and the gyro std 0.013–0.026
  rad/s (MH_01: 0.003–0.007), above the default stillness limit of 0.02.
  Alignment uses 0–3.5 s with the limit raised to 0.04 for this window.
  The vibration is zero-mean: the window's mean gyro (−0.00220, 0.02136,
  0.07770) rad/s matches the reference gyro bias (−0.00223, 0.02070,
  0.07635) to 1.5e-3 rad/s.

### Results (measured, 50 seeds; median across seeds)

| Noise × datasheet | Pooled NIS | NEES (9) | in95 | Position RMSE | Tilt RMSE | Heading RMSE | Accel-bias error |
|---|---|---|---|---|---|---|---|
| **1 (NIS-tuned)** | **3.01** | 1537 | 0.94 | 1.29 m | 2.62° | 5.7° | 0.43 m/s² |
| 2 | 2.96 | 968 | 0.95 | 1.28 m | 2.61° | 5.3° | 0.42 m/s² |
| 4 | 2.89 | 479 | 0.96 | 1.28 m | 2.61° | 4.9° | 0.42 m/s² |
| 8 (MH_01's choice) | 2.82 | 204 | 0.97 | 1.31 m | 2.60° | 5.2° | 0.42 m/s² |
| 16 | 2.75 | 80 | 0.97 | 1.36 m | 2.60° | 4.9° | 0.42 m/s² |

IMU-only strapdown from the aligned start: 3.1 m after 10 s, 37 m after
30 s, 203 m after 60 s.

Position is as good as on MH_01, but attitude NEES is enormous at every
scale: tilt disagrees with the reference by a nearly constant 2.6°, and the
accelerometer-bias "error" is 0.42 m/s². These are the same disagreement
(0.42 / 9.81 ≈ 2.4°), so the question is which side is wrong.

**Which side is wrong.** The accelerometer bias each side reports
(m/s², end of run, filter at ×8, median of 10 seeds):

| | x | y | z |
|---|---|---|---|
| MH_01 reference | −0.025 | 0.136 | 0.076 |
| MH_01 filter | −0.024 | 0.134 | 0.080 |
| V1_01 reference | −0.014 | **0.548** | 0.068 |
| V1_01 filter | −0.024 | **0.132** | 0.086 |

On V1_01 the filter learns the bias that the MH_01 reference reports for the
same IMU, with σ ≈ 0.02 m/s². Started at the V1_01 reference's 0.548, it is
pulled back to 0.134 by the flight data. The reference's two gyro biases
agree across the flights to 1e-3 rad/s; only the accelerometer's y axis
"jumps" fourfold.

Held-out offset check (`euroc_reference_check`): fit a constant body-frame
attitude offset between filter and reference on the first half of each run,
correct the reference by it, score only the second half (10 seeds, median):

| Flight, scale | NEES (9), raw reference | NEES (9), offset-corrected | Tilt, raw → corrected | NEES (6), pos + vel |
|---|---|---|---|---|
| MH_01 ×8 | 9.1 | 12.6 | 0.41° → 0.44° | 5.4 |
| MH_01 ×16 | 5.7 | 7.2 | 0.45° → 0.38° | 4.3 |
| V1_01 ×1 | 1499 | 145 | 2.45° → 0.77° | 6.3 |
| V1_01 ×8 | 217 | 21 | 2.43° → 0.68° | 4.3 |
| V1_01 ×16 | 82 | 9.7 | 2.44° → 0.70° | 3.8 |

### Findings

1. **The V1_01 reference attitude appears offset from the IMU by about
   2.5°.** Removing a constant offset, fitted on half the flight, cuts tilt
   error on the other half from 2.4° to 0.7° at every noise scale. On MH_01
   the same correction does nothing useful: there is no offset to remove.
   The reference's own batch fit seems to have absorbed the offset into its
   accelerometer bias (0.55 m/s², against 0.14 for the same IMU on MH_01).
   This is our inference from the data, not a documented dataset property;
   an IMU bias change between the recordings cannot be fully ruled out, but
   the filter's own flight-data estimate argues against it. The camera images,
   checked without any filter, independently confirm that V1_01's reference
   attitude is off but disagree on its size (see "Camera geometry check").

2. **Position carries over; it is independent of the attitude question.**
   With MH_01's settings unchanged (×8), position RMSE is 1.31 m (MH_01:
   1.35 m), and position + velocity NEES (6 states, no attitude involved) is
   4.3 against an honest 6: slightly cautious, not overconfident.

3. **The NIS-tuned scale does not carry over.** NIS picks ×1 on V1_01
   against ×8 on MH_01, although V1_01 vibrates more at rest. Position +
   velocity NEES agrees with NIS (honest at ×1–×2 on V1_01, ×4–×8 on MH_01).
   Accuracy hardly depends on the choice (1.28–1.36 m across a 16× range),
   and NIS moves only from 3.01 to 2.75 across that range: a weak signal, as
   noted on MH_01.

4. **Attitude honesty on V1_01 cannot be judged cleanly.** Even after the
   offset correction, attitude NEES only reaches honest at ×16. The fitted
   offset also absorbs part of the filter's own heading error (heading and
   body axes mix at this IMU's steep mount), so the corrected numbers are a
   rough check, not a verdict.

**Limits.**

* Two flights, with the same IMU, both "easy". The reference attitude on
  V1_01 is suspect, so attitude results there are not comparable to MH_01.
* The offset check fits an offset from the filter's own output; it is a
  diagnostic, never fed back into the filter or used to tune it.

## Camera geometry check

**Question.** Before camera measurements go into a filter: are the camera
model, the calibration and the image timing right? And can the images say
anything, independently of the filter, about the V1_01 reference attitude?

**Command** (needs the `vision` extra, OpenCV):

```bash
.venv/bin/python -m aerotrace.experiments.camera_check \
    --data data/raw/euroc/MH_01_easy.zip data/raw/euroc/V1_01_easy.zip
.venv/bin/python -m aerotrace.experiments.euroc_reference_check \
    --configs configs/euroc_mh01.yaml configs/euroc_v101.yaml --trials 10 \
    --camera-check results/camera_check/summary.json
```

**Setup** (math in `estimation_math.md` §19).

* **Images:** EuRoC stereo pair, 752 × 480 greyscale at 20 Hz, timestamps
  identical between the cameras and equal to IMU sample times. The two
  flights' camera (and IMU) `sensor.yaml` files are byte-identical.
* **Camera model:** pinhole with radial-tangential distortion, in NumPy.
  It matches OpenCV's `projectPoints` to 2e-13 px.
* **Tracking** (images only): about 150 Shi-Tomasi corners per frame,
  followed by pyramidal Lucas-Kanade flow, kept only if tracking back
  lands within 0.5 px of the start. Left/right matches use the same flow.
* **Checks** (epipolar Sampson distance, in pixels):
  * stereo matches against the calibrated extrinsics alone (every 20th
    frame);
  * tracks 5 frames (0.25 s) apart, against camera poses built from the
    reference trajectory and the extrinsics; pairs with < 5 cm of camera
    translation skipped;
  * the same with the reference clock shifted by −20…+20 ms;
  * controls: extrinsic rotation replaced by identity, or inverted;
  * the constant body-frame attitude offset of the reference that best
    explains the camera motion (robust cost: mean of min(d, 2 px)).

### Results (measured; per-feature errors, median)

| | MH_01_easy | V1_01_easy |
|---|---|---|
| Frames / frame pairs used | 3637 / 1816 | 2870 / 1430 |
| Stereo (calibration only) | **0.088 px** (p90 0.44, 96 % < 1 px) | **0.107 px** (p90 0.54, 95 % < 1 px) |
| Temporal (reference poses) | **0.185 px** (p90 0.84, 92 % < 1 px) | 0.945 px (p90 2.44, 53 % < 1 px) |
| Clock shift at the minimum | +0.15 ms | +0.15 ms |
| ±10 ms / ±20 ms clock shift | 0.43–0.45 / 0.74–0.77 px | 1.02–1.04 / 1.24–1.25 px |
| Control: extrinsic rotation = identity | 11.2 px | 17.0 px |
| Control: extrinsic inverted | 10.7 px | 15.8 px |
| Best constant reference-attitude offset | 0.11° | **3.64°** (2.95°, −0.20°, −2.13° about body x, y, z) |
| Temporal after removing it | 0.185 px | 0.533 px |

The V1_01 offset splits into about 1.0° of tilt and 3.5° about
world-vertical (heading). The offset the filter implies (previous section,
×8) is about 2.7° of tilt and 0.1° of heading.

Filter scored against the reference corrected by the **camera-measured**
offset (second half of each run, 10 seeds, median; no filter output is used
to make this correction):

| Flight, scale | NEES (9): raw → camera-corrected | Tilt RMSE: raw → camera-corrected |
|---|---|---|
| MH_01 ×8 | 9.1 → 9.3 | 0.41° → 0.40° |
| V1_01 ×8 | 217 → 82 | 2.43° → 1.50° |
| V1_01 ×16 | 82 → 32 | 2.44° → 1.51° |

### Findings

1. **The camera model, calibration and timing are right.** Stereo matches
   fit the calibration to 0.09–0.11 px, and on MH_01 tracks fit the
   reference motion to 0.19 px. The best clock shift is +0.15 ms on both
   flights (one image interval is 50 ms), so no time offset needs
   estimating. Deliberately wrong extrinsics give errors 60× larger, so the
   check is sensitive.

2. **The images independently confirm a V1_01 reference-attitude error.**
   With the same, byte-identical camera calibration, MH_01 needs no
   correction (0.11°) while V1_01 needs 3.6°. A camera-extrinsic error
   would affect both flights equally, so the error is in V1_01's reference.
   Correcting the reference by the camera's offset alone, with nothing
   taken from the filter, cuts the filter's V1_01 tilt error from 2.4° to
   1.5° and changes nothing on MH_01.

3. **The two methods disagree on the size and direction of that error.**
   The filter (through gravity and the accelerometer) sees about 2.7° of
   tilt; the camera sees about 1.0° of tilt plus 3.5° of heading. And even
   after the camera's correction, V1_01's temporal error (0.53 px) stays
   3× MH_01's (0.19 px). A constant offset does not fully describe the
   V1_01 reference error; it may vary over the flight. In an exploratory
   run (not part of the scripts), adding a constant lever arm between the
   reference point and the IMU to the fit left it unchanged (0.532 px).

**Limits.**

* The fitted offsets are diagnostics of the dataset's reference, never fed
  to an estimator.
* The temporal check is blind to errors along each point's epipolar line
  and to the overall scale of the translation.
* V1_01's motion is faster than MH_01's, so some of its larger temporal
  error may be tracking (motion blur), although its stereo error is only
  slightly larger (0.107 vs 0.088 px).


## MSCKF on simulated flights (IMU + camera, no position fixes)

**Question.** Can tracked camera features replace position fixes? Does the
filter stay honest when the only aiding is the camera?

**Command:**

```bash
.venv/bin/python -m aerotrace.experiments.run_msckf_sim --config configs/msckf_sim.yaml --trials 50
```

**Setup** (math in `estimation_math.md` §20; camera model in
`simulation/camera3d.py`).

* **Flight and IMU:** `configs/sim3d_bias_outage.yaml` (120 s, 614 m flown,
  constant accelerometer and gyro biases). **No position fixes at all**; the
  file's fix and outage settings are unused.
* **Start:** initial errors drawn and declared: 0.1 m, 0.1 m/s, 0.57° per
  axis. Position and heading cannot be corrected by a camera, so these
  initial errors stay.
* **Camera:** forward-looking, EuRoC-like pinhole (752 × 480, f = 458 px, no
  distortion), 20 Hz, 10 cm ahead of the IMU. 3000 landmarks uniform in a
  200 × 140 × 40 m box, none within 5 m of the path; seen between 1 and
  60 m. Pixel noise 1 px (white, per axis). Each track is lost with
  probability 2 % per frame and re-detected under a new id. Data
  association is perfect (no wrong matches): an idealization.
* **Filter:** matched noise (1 px, the simulator's IMU noise), 10-pose
  window (0.5 s), features used once seen in ≥ 3 poses, χ² gate at 0.99,
  observability constraint on (`estimation_math.md` §20).

### Results (measured, 50 seeds; median [5th, 95th percentile])

| Metric | MSCKF (IMU + camera) | Ideal |
|---|---|---|
| Position RMSE | 0.75 [0.44, 1.07] m | |
| Final position error | 0.52 [0.20, 1.18] m = **0.085 %** [0.032, 0.192] of distance | |
| IMU-only strapdown final error | 6159 [5011, 7106] m | |
| Tilt / heading RMSE | 0.13° / 0.49° | |
| Mean NEES position / velocity / attitude | **2.98 / 2.80 / 2.77** | 3 each |
| Mean NEES 9 navigation states / all 15 | **8.93 / 14.99** | 9 / 15 |
| Mean heading NEES (mean over seeds; median 0.61) | **0.99** | 1 |
| Camera NIS per DOF (pooled, all features) | **1.005** | 1 |
| Features passing the gate | 99.0 % | 99 % (gate at 0.99) |
| Features used / tracked per frame | 16 / 224 | |

A 3° error in the camera mounting (one 40 s seed, exploratory run; the
pitch case is a test):

| Mounting error (3°) | Final error | Tilt RMSE | NEES (9) | Camera NIS per DOF |
|---|---|---|---|---|
| none | 1.11 m | 0.19° | 11 | 1.007 |
| about the optical axis | 8.16 m | 1.08° | 2576 | 1.022 |
| camera pitch | 7.12 m | 1.65° | 1694 | 1.030 |
| camera pan | 3.37 m | 0.67° | 1586 | 1.018 |

### Findings

1. **The camera stops IMU drift.** Without any position fix, the error stays
   below a metre over 614 m (0.09 % of distance), against 6 km for the IMU
   alone. What remains is mostly the unobservable start: the initial
   heading error rotates the whole path about the start point.
2. **The filter is honest when its models are right.** NEES matches its
   degrees of freedom for position, velocity, attitude and all 15 states,
   the camera NIS per DOF is 1.005 over about 39 000 features per run, and
   the gate rejects exactly the 1 % it should. The filter's own position
   1σ tracks the actual error over the whole flight (figure).
3. **The filter cannot detect a wrong camera calibration.** A 3° mounting
   error makes the estimate wrong and 150–300× overconfident, while the
   camera's NIS barely moves (1.02–1.03): the filter bends its attitude
   estimate until the tracks look consistent again. Calibration has to be
   checked separately, as the camera geometry check does.
4. **The observability constraint changes nothing here, and needs a good
   start.** On this flight the standard MSCKF is already honest about
   heading (heading NEES 1.03 vs 0.99 constrained; the other numbers nearly
   unchanged): errors stay small, so the linearization points barely move. The
   benefit shows on real data (next section). Exploratory runs (16–20
   seeds) with a 3° initial attitude error instead of 0.57° found the
   constraint's weakness: the blind directions are computed from the
   estimates, so with a bad start the constrained filter corrects tilt more
   slowly (tilt RMS 2.1° vs 1.3° in the first 2 s) and is overconfident in
   tilt for about 20 s (squared tilt error over its own variance 37–49,
   ideal about 1), recovering by 40 s; position RMSE 1.03 vs 0.72 m.
   Applying only one half of the constraint (prediction or camera rows) is
   worse than either the full constraint or none (heading NEES 29–40).

**Stereo** (`configs/msckf_sim_stereo.yaml`: identical, plus a second camera
11 cm to the right with its own 1 px noise; same seeds, so the left camera's
data are identical; measured, 50 seeds):

```bash
.venv/bin/python -m aerotrace.experiments.run_msckf_sim --config configs/msckf_sim_stereo.yaml --trials 50 --output results/msckf_sim_stereo
```

| Metric | One camera | Stereo |
|---|---|---|
| Position RMSE | 0.75 [0.44, 1.07] m | **0.54** [0.32, 0.92] m |
| Final error (% of distance) | 0.52 m (0.085 %) | **0.40** m (0.066 %) |
| Tilt / heading RMSE | 0.133° / 0.488° | 0.109° / 0.440° |
| Mean NEES position / velocity / attitude (3) | 2.98 / 2.80 / 2.77 | 2.71 / 2.66 / 2.75 |
| Camera NIS per DOF (1) | 1.005 | 1.004 |

5. **Stereo cuts the error by about a quarter and stays honest.** Most
   landmarks here are 5–60 m away, where an 11 cm baseline adds little
   parallax, so the gain comes mainly from the extra views. Heading is
   still unobservable and its error barely changes.

Figure: `results/msckf_sim/msckf_sim.png` (stereo:
`results/msckf_sim_stereo/msckf_sim.png`).

## MSCKF on real EuRoC data (real IMU + real cameras, no position fixes)

**Question.** Does the MSCKF work on the real recordings, with real
tracking errors, real IMU noise and no position fixes at all?

**Command** (needs the `vision` extra):

```bash
.venv/bin/python -m aerotrace.experiments.run_msckf_euroc --config configs/msckf_euroc.yaml --trials 10
```

**Setup.**

* **Data:** real IMU and real cam0 images of MH_01_easy (154 s, 3078
  frames, 73 m flown) and V1_01_easy (140 s, 2801 frames, 59 m). No position
  fixes. Same start as the earlier EuRoC sections: at-rest alignment on the
  IMU (tilt, gyro bias), heading aid = reference heading + 2° random error,
  initial position = reference + 0.05 m random error (the start defines the
  origin). Seeds change only those two draws.
* **Tracking:** the KLT tracker of the camera geometry check (150 corners,
  forward-backward check), run once per flight on the images only. For
  stereo, each left feature is also found in the cam1 image (KLT with the
  forward-backward check) and kept if it is within 1 px (Sampson distance)
  of the calibrated epipolar constraint: on MH_01 real matches have a median
  of 0.09 px and 97 % are below 1 px. 82 % (MH_01) and 78 % (V1_01) of
  features get a right match. The left tracks are identical in every mode.
* **Filter settings** and how they were chosen:
  * IMU noise ×8: selected earlier by the position-fix NIS on MH_01; not re-tuned.
  * Pixel noise 0.7 px: the camera NIS per DOF is 0.48 at 1 px and 1.7 at
    0.5 px on MH_01 (10-pose window); 0.7 px gives 0.94. NIS uses no
    reference.
  * Rest detection: median image motion < 0.3 px for 3 frames in a row.
    **Chosen on MH_01 using the reference speed**: a single frame below
    0.5 px also fired on 25 frames while the drone moved at 0.3–0.4 m/s past
    distant walls, and those false stops caused metres of error. With the
    3-frame rule at 0.3 px it fired on 234 of the 308 frames where the
    reference is at rest and on none while moving. V1_01 is the held-out
    check: it fired 13 times, all in the last second after landing
    (reference speed ≤ 0.6 cm/s).
  * Window length: 10 and 20 poses (0.5 s and 1.0 s), both reported.
  * Observability constraint on (heading and absolute position kept
    unobservable, `estimation_math.md` §20). The standard filter without it
    is compared below.
  * Camera modes: `mono` (cam0), `stereo` (cam0 + cam1, same settings,
    pixel noise not re-tuned) and `stereo_no_rest` (stereo with the rest
    detection off).
* **Evaluation** against the dataset reference, with **no trajectory
  alignment**: the errors include the start's position and heading error.

### Results (measured, 10 seeds; median [5th, 95th percentile])

**One camera (`mono`):**

| | MH_01, 10 poses | MH_01, 20 poses | V1_01, 10 poses | V1_01, 20 poses |
|---|---|---|---|---|
| Position RMSE | 0.52 [0.48, 0.63] m | **0.30** [0.21, 0.56] m | 0.36 [0.23, 0.42] m | **0.27** [0.21, 0.35] m |
| Final error | 1.15 m (1.6 %) | 0.36 m (0.5 %) | 0.26 m (0.4 %) | 0.26 m (0.4 %) |
| Maximum error | 1.19 m | 0.61 m | 0.70 m | 0.54 m |
| Heading RMSE (final) | 3.2° (6.0°) | 2.9° (6.3°) | 1.9° (3.4°) | 3.5° (3.2°) |
| Filter's own final heading 1σ | 1.7° | 1.2° | 1.5° | 1.1° |
| Mean heading NEES (ideal 1) | **3.5** | 5.6 | **1.2** | 7.7 |
| Tilt RMSE | 0.68° | 0.48° | 2.51° | 2.43° |
| Mean NEES pos / vel / att (ideal 3) | 12.5 / 7.1 / 14.3 | 5.4 / 9.4 / 15.8 | 11.7 / 14.0 / 632 | 19.5 / 10.8 / 835 |
| Camera NIS per DOF (ideal 1) | 0.94 | 1.46 | 1.05 | 1.90 |
| Features passing the gate | 93 % | 88 % | 94 % | 87 % |
| IMU-only strapdown final error | 4920 m | 4920 m | 2300 m | 2300 m |

**Stereo (`stereo`):**

| | MH_01, 10 poses | MH_01, 20 poses | V1_01, 10 poses | V1_01, 20 poses |
|---|---|---|---|---|
| Position RMSE | **0.24** [0.19, 0.46] m | 0.38 [0.31, 0.62] m | 0.33 [0.18, 0.39] m | **0.13** [0.09, 0.19] m |
| Final error | 0.26 m (0.36 %) | 0.22 m (0.31 %) | 0.12 m (0.21 %) | 0.11 m (0.18 %) |
| Maximum error | 0.44 m | 0.84 m | 0.59 m | 0.26 m |
| Heading RMSE (final) | 1.3° (1.1°) | 4.2° (7.7°) | 2.5° (3.5°) | 3.4° (1.9°) |
| Filter's own final heading 1σ | 1.2° | 0.8° | 1.2° | 0.8° |
| Mean heading NEES (ideal 1) | **1.1** | 21.3 | 3.5 | 10.1 |
| Mean NEES pos / vel / att (ideal 3) | 9.8 / 8.3 / 16.6 | 11.2 / 10.5 / 35.9 | 14.2 / 20.5 / 1033 | 5.2 / 8.0 / 1321 |
| Camera NIS per DOF (ideal 1) | 0.70 | 1.24 | 1.31 | 2.27 |
| Features passing the gate | 92 % | 86 % | 91 % | 85 % |

**Stereo without rest detection (`stereo_no_rest`):** the same as `stereo`
to within 0.02 m in every column (RMSE 0.23 / 0.37 / 0.33 / 0.13 m), with no
zero-velocity updates at all.

**Standard MSCKF vs observability-constrained** (same data, seeds and
settings; standard = `observability_constrained: false`):

| | MH_01, 10 | MH_01, 20 | V1_01, 10 | V1_01, 20 |
|---|---|---|---|---|
| Heading NEES, standard → constrained (ideal 1) | 31.6 → **3.5** | 25.8 → **5.6** | 22.6 → **1.2** | 311 → **7.7** |
| Own final heading 1σ, standard → constrained | 0.88° → 1.69° | 0.45° → 1.15° | 0.73° → 1.53° | 0.46° → 1.09° |
| Heading RMSE, standard → constrained | 5.1° → 3.2° | 2.7° → 2.9° | 4.1° → 1.9° | 9.5° → 3.5° |
| Attitude NEES, standard → constrained (ideal 3) | 37.5 → 14.3 | 35.9 → 15.8 | 664 → 632 | 1081 → 835 |
| Position RMSE, standard → constrained | 0.55 → 0.52 m | 0.24 → 0.30 m | 0.21 → 0.36 m | 0.59 → 0.27 m |

Without rest detection (exploratory run, MH_01, IMU ×1, 1 px), the filter
diverged: the drone sits still for the first 15 s of the run, nothing can be
triangulated, the IMU drifts 4 m and 0.6 m/s unchecked, and the camera
updates after take-off never recover (final error 6.3 km).

### Findings

1. **The camera replaces the position fixes on real data.** With no
   position fixes, position RMSE is 0.3–0.5 m on both flights with one
   camera and 0.13–0.38 m with stereo, against 2–5 km for the IMU alone.
   The best results (0.13–0.24 m RMSE, stereo) are
   comparable in size to published filter-based results on these
   sequences, which are usually reported after trajectory alignment (not
   applied here).
2. **Standing still has to be handled.** At rest there is no parallax and
   the camera gives no updates. Detecting rest from the images and applying
   a zero-velocity update fixed the divergence. One-frame detection was not
   safe: slow flight past distant walls looks still for single frames.
3. **Heading drift is the largest error left.** The camera cannot observe
   heading; it drifts by 3–6° over a flight. Part of it is the gyro z-bias,
   which the camera only sees weakly (on MH_01 the standard filter ends at
   0.0775 rad/s against the reference 0.0783; a 0.001 rad/s error is 9° over
   150 s).
4. **The observability constraint makes the heading confidence far more
   honest.** The standard MSCKF claimed heading 4–10× more precisely than it
   was (heading NEES 23–311, ideal 1). With the constraint the filter's
   heading 1σ roughly doubles and heading NEES drops to 1.2–7.7; the
   heading error itself also falls on three of the four runs. It is still
   overconfident with 20 poses (NEES 5.6 and 7.7). Position changes in both
   directions (0.21 → 0.36 m and 0.59 → 0.27 m on V1_01): no accuracy claim
   is made from four runs. Position NEES (5–20) remains too high: the filter
   is still overconfident in position, for reasons not established here.
5. **Stereo makes the end point much more accurate, but is not better
   everywhere.** Final error falls on all four runs (1.15 → 0.26, 0.36 →
   0.22, 0.26 → 0.12, 0.26 → 0.11 m) and the best RMSE on each flight is a
   stereo run (0.24 m on MH_01, 0.13 m on V1_01). But RMSE is worse on one
   run (MH_01, 20 poses: 0.30 → 0.38 m, where heading drifts to 7.7° and is
   overconfident, NEES 21). The camera NIS moves away from 1 (0.70–2.27):
   the 0.7 px noise was set for one camera and not re-tuned, and the
   20-pose runs are again the least honest.
6. **With stereo, rest detection is no longer needed.** The 11 cm baseline
   gives depth without motion, so the clones of a stationary drone are
   constrained by the images alone: the 15 s at rest on MH_01 that made the
   single-camera filter diverge (6.3 km) is handled without any
   zero-velocity update, and the results are unchanged.
7. **The window length question is open.** With one camera and the constraint, 20 poses
   gave the lower position error on both flights (0.30 vs 0.52 m and 0.27
   vs 0.36 m) but the less honest heading. Without it, 20 poses was better
   on MH_01 and worse on V1_01. With two flights, no general choice can be
   made.
   With stereo, 10 poses was better on MH_01 and 20 on V1_01.
8. **V1_01's attitude NEES (630–1320) is dominated by its reference.** Its
   tilt "error" of 2.5° is the size of the reference-attitude problem found
   in the previous sections; position on V1_01 is as good as on MH_01.

**Limits.**

* Two flights, both "easy", both indoors. Settings (pixel noise, rest
  detection) were chosen on MH_01; only the rest detection had a clean
  held-out check, and V1_01 had little rest to detect.
* Seeds vary only the synthetic start; the real IMU and images are one
  recording each, so the 5–95 % bands understate the run-to-run spread a
  new flight would show.
* The camera extrinsics and intrinsics come from the dataset calibration
  and are not estimated online; as the simulation shows, an error in them
  would not be detected by the filter.
* No loop closure: the error of any odometry grows without bound over
  longer flights. The stereo pixel noise was not re-tuned (camera NIS
  0.70–2.27).

Figure: `results/msckf_euroc/msckf_euroc.png`.

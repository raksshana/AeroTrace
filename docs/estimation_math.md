# Estimation mathematics — 2D linear Kalman filter

This note derives every equation used in `python/aerotrace/estimation/`, and
explains the reasoning behind each implementation choice. Code references are
given as `file:function`.

---

## 1. Frames, units, state

- **Frame:** local, right-handed 2D world frame; **x = east, y = north**.
- **Units:** SI — m, s, m/s, m/s². Timestamps are integer nanoseconds.
- **No orientation or gravity in the 2D model.** The synthetic accelerometer
  reports world-frame acceleration directly. Rotations, gravity
  and bias states are left for a future 3D filter.

```
state        x = [px, py, vx, vy]^T     (m, m, m/s, m/s)
input        u = [ax, ay]^T             measured acceleration (m/s²)
measurement  z = [px, py]^T + noise     synthetic position fix (m)
```

The x and y axes never interact in this model, so every matrix is two copies
of a 1D [position, velocity] block. It is often easiest to reason about one
axis.

---

## 2. Motion model: where F and B come from

Assume acceleration `a` is **constant** over a step of length `dt`
(a *zero-order hold*). Integrating once and twice:

```
v(t+dt) = v + a dt
p(t+dt) = p + v dt + ½ a dt²
```

This is exact for constant `a`. In matrix form, `x⁺ = F x + B u`:

```
F = [[1, 0, dt, 0 ],        B = [[½dt², 0    ],
     [0, 1, 0,  dt],             [0,    ½dt² ],
     [0, 0, 1,  0 ],             [dt,   0    ],
     [0, 0, 0,  1 ]]             [0,    dt   ]]
```

- `F` says: new position = old position + velocity × dt; velocity carries over.
- `B` says how one acceleration sample pushes position (½dt²) and velocity (dt).

Code: `kalman_2d.py:transition_matrices`.

### Which sample drives which interval? (causality)

The sample taken at `t_k` drives the interval `[t_k, t_{k+1})`. The filter
therefore uses only measurements that have already arrived; it never uses a
future sample. The final IMU sample is consequently unused. A test corrupts
one sample and checks that no earlier estimate changes
(`test_estimator_is_causal`).

### How big is the zero-order-hold error?

The true acceleration varies within each 10 ms step, so holding it constant
is an approximation. Measured on the default figure-eight with **zero** noise
and exact initialization, dead reckoning drifts at most **≈ 6 cm over 120 s**
(`test_dead_reckoning_noise_free_figure_eight_error_is_small`). That is
negligible next to the metre-level effects of sensor noise, which is why
`filter.model_accel_std` defaults to 0. If a trajectory had much higher jerk,
or the IMU rate were much lower, this term would be the place to account
for it.

---

## 3. Process noise: where Q comes from

The accelerometer reports `u = a_true + w`, with `w ~ N(0, σ_a² I)` drawn
independently each sample and held for that step. Define the estimation error
`e = x̂ − x`. Subtracting the true dynamics from the estimated ones:

```
e⁺ = F e + B w
```

Taking the covariance of both sides, with `e` and `w` independent:

```
P⁺ = F P Fᵀ + B (σ_a² I) Bᵀ
                └──── Q ────┘
```

Per axis:

```
Q_axis = σ_a² [[dt⁴/4, dt³/2],
               [dt³/2, dt²  ]]
```

Key points to be able to defend:

- **Q is derived from the sensor model, not hand-tuned.** Because sample
  noise enters through `B`, `Q = σ_a² B Bᵀ` is *exactly* the covariance the
  noise injects under the zero-order-hold model.
- **The off-diagonal term `dt³/2` is essential.** One acceleration error
  moves both position and velocity, so their errors are correlated. Dropping it was verified (by deliberately
  injecting that bug during development) to fail the NEES consistency test.
- **Units check:** σ_a² (m²/s⁴) × dt⁴ (s⁴) = m² for position ✓, and
  × dt² = m²/s² for velocity ✓.
- **Per-sample σ vs. noise density.** Datasheets give a noise density `n_a`
  in (m/s²)/√Hz; the per-sample std at rate `f` is `σ_a = n_a √f`.

Code: `kalman_2d.py:process_noise`.

---

## 4. Prediction step

```
x_pred = F x + B u
P_pred = F P Fᵀ + Q
```

`F P Fᵀ` is the standard rule for propagating covariance through a linear
map: if `y = F e`, then `Cov(y) = F Cov(e) Fᵀ`. Prediction always **adds**
uncertainty (Q is positive semi-definite) and spreads it from velocity into
position through the `dt` terms of F.

Code: `kalman_2d.py:predict`.

---

## 5. Correction (measurement update)

A position fix observes position directly:

```
z = H x + v,   H = [[1,0,0,0],[0,1,0,0]],   v ~ N(0, R),   R = σ_p² I
```

Update equations:

```
y = z − H x_pred                 innovation: how surprising the fix is
S = H P_pred Hᵀ + R              innovation covariance: how big y should be
K = P_pred Hᵀ S⁻¹                Kalman gain
x = x_pred + K y
P = (I − K H) P_pred (I − K H)ᵀ + K R Kᵀ      (Joseph form)
```

### Intuition for K

In 1D with prediction variance `P` and measurement variance `R`:
`K = P / (P + R)`.

- `P ≪ R` (confident prediction, noisy fix) → K ≈ 0 → mostly ignore the fix.
- `P ≫ R` (prediction drifted, e.g. after an outage) → K ≈ 1 → jump to the fix.
- `P = R` → K = ½ → move halfway (`test_update_hand_computed_case`).

`K` is the gain that minimizes the posterior error variance (trace of `P`)
among all linear updates `x_pred + K y`. For Gaussian noise, it is also the
exact Bayesian posterior.

### Why a fix also corrects velocity

Prediction builds up correlation between position and velocity errors
(the off-diagonal blocks of `P`). The gain's velocity rows are proportional
to that correlation, so a position fix also improves the velocity estimate,
even though velocity is never measured directly
(`test_update_corrects_velocity_through_correlation`).

### Why the Joseph form?

The textbook short form `P = (I − K H) P_pred` is algebraically equal *only
when K is exactly optimal*. In floating point, small errors in `K` can make
the short form slightly asymmetric or even indefinite, giving a negative
variance. The Joseph form is a sum of two symmetric positive semi-definite
terms, so it stays valid for *any* gain. We additionally symmetrize
`½(P + Pᵀ)` to remove round-off. A test checks that the two forms agree in
well-conditioned cases.

### Why a linear solve instead of `inv(S)`?

`K S = P_pred Hᵀ`. Transposing, and using the symmetry of `S` and `P_pred`,
gives `S Kᵀ = H P_pred`, so `K = solve(S, H P_pred)ᵀ`. Solving the system
directly is cheaper and more accurate than forming `S⁻¹` and multiplying.
This matters more for larger measurement vectors later on.

Code: `kalman_2d.py:update`.

---

## 6. Missing measurements (outages)

If no fix exists at a timestamp, **the update is skipped entirely**. The
covariance keeps the growth from prediction and is never reset or clamped.
This is what makes the filter honest during outages: its reported
uncertainty grows exactly as the model says it should, and the first fix
after the outage gets a large gain because `P` is large.

Outage fixes are **removed** from the estimator's input stream (not flagged
or NaN'd), so they cannot be used by accident. Tests:
`test_outage_skips_updates_and_uncertainty_grows_then_recovers`, and
`test_kalman_with_no_fixes_equals_dead_reckoning` (a filter with no fixes
must reproduce dead reckoning bit-for-bit).

---

## 7. Dead-reckoning baseline (B0)

B0 runs the *same* prediction step with no updates, from the *same* initial
estimate. The only difference between B0 and B1 is therefore the correction
step, so any performance gap is attributable to it.

Expected growth of dead-reckoning error, per axis, from theory (not a
measured result):

| Source | Position-error std after time T |
| --- | --- |
| initial position error σ_p0 | σ_p0 (constant) |
| initial velocity error σ_v0 | σ_v0 · T |
| white accelerometer noise σ_a at step dt | ≈ σ_a · √(dt · T³ / 3) |
| constant accel bias b (not modeled in Q) | ½ · b · T² |

With the default config (σ_v0 = 0.5 m/s, σ_a = 0.05 m/s², dt = 0.01 s) and
T = 120 s, initial velocity error dominates: about 60 m from that term,
versus about 4 m from noise. Measured values are in `experiments.md`.

---

## 8. Initialization

The initial estimate is drawn once as `x̂₀ ~ N(x_true(0), P0)`, with
`P0 = diag(σ_p0², σ_p0², σ_v0², σ_v0²)`. This is a **simulated independent
initialization**: truth is used only to generate the noisy draw, just as it
is used to generate noisy measurements. The estimator sees only `(x̂₀, P0)`.
Because the draw is consistent with `P0`, the initial covariance is honest by
construction. Both estimators receive the same `(x̂₀, P0)`.

If a fix exists at `t₀`, it is applied immediately. This is valid because
the fix's noise is independent of the initialization error.

---

## 9. Consistency check (NEES)

A filter can produce plausible-looking trajectories while being wrong about
its own uncertainty. The **normalized estimation error squared** tests this:

```
NEES_k = e_kᵀ P_k⁻¹ e_k,   e_k = x̂_k − x_true(t_k)
```

If the model is correct and the assumed noise matches the true noise, then
`e_k ~ N(0, P_k)` and NEES is χ² with 4 degrees of freedom: **mean 4**,
variance 8. Averaged over `R` independent Monte Carlo runs, its standard
deviation is `√(8/R)`.

- Mean NEES ≫ 4: the filter is **overconfident** (errors are larger than P
  claims). This is dangerous.
- Mean NEES ≪ 4: the filter is **underconfident** (P is too pessimistic).

`test_matched_filter_is_statistically_consistent` runs 100 seeds and checks
the mean NEES at five checkpoints (before, during and after an outage),
for both B0 and B1, against a ±3.29σ (~99.9 %) band. In an exploratory run
of 200 seeds, the mean NEES stayed between 3.94 and 4.08 at every checkpoint.
This test is the most comprehensive single check: it fails if F, B, Q, R,
the gain or the covariance bookkeeping are mutually inconsistent. During
development, deliberately injecting bugs (σ instead of σ² in Q, dropping
Q's off-diagonal term, omitting the `K R Kᵀ` Joseph term) each made the
test suite fail.

---

## 10. Known limitations of the 2D model

- **No bias state (plain filter).** A constant accelerometer bias is not in
  Q's noise model, so with a bias the plain filter becomes overconfident
  during outages (NEES far above 4, measured in `experiments.md`). §11
  adds a bias-estimating variant that fixes this.
- **Fixes must land on IMU timestamps.** Off-grid fixes are rejected rather
  than interpolated. Asynchronous handling is future work.
- **Matched noise is idealized.** The default `filter` settings equal the
  simulator's true noise. Real filters must be tuned, which is a planned
  mismatch experiment.
- **White Gaussian noise only.** No outliers, correlated noise, or
  multipath-like errors yet (planned robustness scenarios).

---

## 11. Bias-estimating filter: adding accelerometer bias to the state

Code: `python/aerotrace/estimation/kalman_bias_2d.py`. The generic
predict/update/replay code in `linear_kf.py` is shared with the plain filter;
only the model matrices differ.

### State and measurement model

```
x = [px, py, vx, vy, bx, by]^T            (m, m, m/s, m/s, m/s², m/s²)
u = a_true + b + w,   w ~ N(0, σ_a² I)    measured acceleration
```

The true acceleration is therefore `a = u − b − w`, and the filter uses
`u − b̂` as its best acceleration estimate. In other words, **it subtracts
its current bias estimate from every accelerometer reading.**

### Where F and B come from

Holding `u` and `b` constant over a step `dt`:

```
p⁺ = p + v dt + ½ (u − b) dt²
v⁺ = v + (u − b) dt
b⁺ = b                         (plus random walk, below)
```

In 2×2 blocks:

```
F = [[I, dt·I, −½dt²·I],        B = [[½dt²·I],
     [0,    I,   −dt·I],             [dt·I  ],
     [0,    0,       I]]             [0     ]]
```

`F` is exactly the matrix exponential `e^{A dt}` of the continuous error
dynamics `A = [[0, I, 0], [0, 0, −I], [0, 0, 0]]`, which a test checks.

### Process noise

There are two independent sources.

1. **White accelerometer noise**, unchanged from §3: `σ_a² B Bᵀ`. It
   touches only the position and velocity blocks.
2. **Bias random walk** `ḃ = w_b`, with continuous intensity
   `q = bias_rw_std²`. Integrating exactly through the dynamics,
   `Q = ∫₀^dt e^{As} G q Gᵀ e^{Aᵀs} ds` with `G = [0; 0; I]`, gives per axis:

   ```
   q · [[ dt⁵/20,  dt⁴/8, −dt³/6],
        [ dt⁴/8,   dt³/3, −dt²/2],
        [−dt³/6,  −dt²/2,  dt   ]]
   ```

   The negative cross terms come from `v̇ = u − b`: a larger true bias makes
   the true velocity and position smaller than the raw-accelerometer
   prediction. A test checks this closed form against numerical integration.

When the simulated bias is constant, the matched setting is
`bias_rw_std = 0`. Real biases wander with temperature and time, and a real
filter needs `bias_rw_std > 0`. With 0, the bias uncertainty only ever
shrinks, so the filter becomes overconfident if the bias drifts. This is
measured in `experiments.md` ("Drifting accelerometer bias"), where the
simulator can also make the bias drift (`imu.bias_rw_std`).

### Initialization

The bias estimate starts at **0** with standard deviation `bias_initial_std`
(default 0.05 m/s² per axis), because nothing is known about the bias at
start-up. The prior std would come from a datasheet in practice. The true
bias is never given to the filter.

### Why position fixes can reveal the bias (observability)

A constant bias makes the prediction drift in a consistent direction,
following ½·b·t². Formally, the observability matrix `[H; HF; HF²]` has full
rank 6, so repeated position fixes determine position, velocity *and* bias.
A test checks the rank. Intuitively, one fix says *where* you are, two say
how fast you are moving, and three say whether that motion is curving more
than the accelerometer claims. That extra curvature is the bias.

### What it costs

Estimating more states means admitting more uncertainty. With no bias
present, the bias-estimating filter is less accurate during an outage than
the plain filter, because it must allow for a bias it has not yet pinned
down. The measured size of this trade-off is in `experiments.md`.

### Consistency check

When the true bias is drawn from the filter's own prior, `N(0, 0.05² I)`,
the model is exactly matched and the full **6-state NEES must average 6**.
`test_full_state_consistency_with_random_bias` checks this over 100 seeds at
checkpoints before, during and after an outage. For comparisons with the
plain filter, NEES is computed on `[p, v]` only, using the marginal
covariance `P[:4, :4]`, so both filters are scored on the same quantities
(ideal value 4).

---

## 12. Innovation gating (outlier rejection)

Code: `linear_kf.py` (`innovation_stats`, `chi2_2dof_quantile`, the
`gate_threshold` option of `replay`) and `kalman_2d.py`
(`run_gated_kalman_filter`).

### The test statistic: NIS

Before applying a fix, compute the innovation `y = z − H x_pred` and its
covariance `S = H P_pred Hᵀ + R`, then the **normalized innovation squared**:

```
NIS = yᵀ S⁻¹ y
```

NIS is the squared length of the innovation, measured in units of its own
expected spread. If the filter is honest and the fix is good,
`y ~ N(0, S)`, so NIS is χ² with 2 degrees of freedom (mean 2). Unlike
NEES, NIS needs **no ground truth**, so a real system can compute it in
flight.

### The gate

Reject the fix if `NIS > γ`, where γ is the χ²₂ quantile at probability
`innovation_gate_prob` (default 0.999). For 2 degrees of freedom the
quantile has a closed form, because the χ²₂ CDF is `1 − e^{−x/2}`:

```
γ = −2 ln(1 − prob)        e.g. prob = 0.999 → γ = 13.82
```

So an honest filter wrongly rejects a fraction `1 − prob` (0.1 %) of good
fixes. A rejected fix is treated **exactly like a missing fix**: no update,
and the covariance keeps growing. A test checks that the gated filter's
history equals the plain filter's history with that fix deleted.

### Why the gate uses S, not a fixed distance

`S` contains the predicted uncertainty `H P_pred Hᵀ`, not only the
measurement noise `R`. After an outage, `P_pred` is large, so S is large and
the gate widens automatically. A fix that disagrees with the drifted
prediction by 11 m is rejected in steady state (NIS ≈ 25) but accepted
right after a 30 s outage (NIS ≈ 9), when the prediction itself is that
uncertain. A gate built on `R` alone could not do this; a test checks that
such a bug is caught.

### Known failure mode: lockout

Hard gating has a weakness. If outliers slip through, which happens when
they are small enough to fall inside the gate or when P is large early on,
the estimate is pulled off. Good fixes then disagree with the corrupted
prediction, are rejected, and the filter may never re-converge.

The measured mechanism (§13) is usually a **velocity** error: two or more
accepted outliers early in a run, while the velocity estimate is still
uncertain, leave a velocity error of about 1 m/s that the filter is
confident about. The position error then grows about 1 m per second,
faster than `sqrt(S)` grows, so the gate never catches up. Remedies are in
§13; measured results are in `experiments.md`.

## 13. Lockout remedies: recovery and Huber down-weighting

Code: `recovery_after` and `huber_k` options of `linear_kf.replay`;
`kalman_2d.py` (`run_recovery_kalman_filter`, `run_huber_kalman_filter`).

### Remedy A: recovery after N consecutive rejections

Keep the hard gate, but count consecutive fixes that fail it. When the
N-th one in a row fails:

```
P ← P0           (the start-up covariance; the state x is kept)
apply the fix with the ordinary update
```

Reasoning: one surprising fix is probably bad. N in a row, under a gate
that wrongly rejects only 0.1 % of good fixes, means either a burst of N
outliers or a filter that has drifted away from the truth. Resetting P to
the start-up uncertainty makes the filter as open-minded as it was at
t = 0, so the fix, and the ones after it, can pull it back. Any accepted
fix resets the count; outages do not.

Cost: if the burst of bad fixes is longer than N, the reset fires *on an
outlier* and the filter jumps toward it. It then accepts the rest of the
burst (they agree with each other), and when good fixes return they fail
the gate, and N of them later the reset fires again, this time on good
data. So the filter recovers, but late. N trades recovery speed against
resistance to long bursts.

### Remedy B: Huber down-weighting

Remove the hard gate. With `d = sqrt(NIS)` (the Mahalanobis distance of
the innovation), give every fix a weight

```
w = 1           if d ≤ k
w = k / d       if d > k             k = sqrt(χ²₂ quantile at huber_prob)
```

and apply it with inflated noise `R / w`. With `huber_prob = 0.95`,
`k = 2.45`: about 5 % of good fixes are slightly down-weighted.

Why this is Huber's estimator. In robust statistics, Huber's loss is
quadratic for small residuals and linear for large ones. Its gradient,
the "influence" of one residual, therefore grows with the residual up to
`k` and then stays constant. Reweighting the measurement by `k / d` is the
same thing written as a Kalman update: for a large innovation the
correction is approximately `(P Hᵀ R⁻¹)(k / d) y`, and since `|y| / d`
is about `sqrt(S)`, the size of the correction stops growing with the size
of the outlier. A test checks this: a 5000 m outlier moves the Huber
estimate no more than a 500 m one, while the plain filter moves 10× more.

Consequences:

* **No lockout.** The weight is never 0, so good fixes always pull a lost
  filter back, a little at a time.
* **Outliers leak in.** A 20 m outlier still gets weight ≈ 0.2–0.3 instead
  of 0, so in ordinary conditions Huber is less accurate than the hard gate.
* This is a one-pass reweighting from the prior innovation. Iterated
  versions (re-solve, recompute weights, repeat) exist; they are not
  implemented here.

Both remedies use only quantities the filter has in flight (NIS, P0, a
count). Neither sees ground truth or outlier labels.

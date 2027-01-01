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

## 14. 3D rotations: conventions and quaternion toolkit

Code: `python/aerotrace/geometry/rotations.py`; tests:
`tests/python/test_rotations.py`. This is the foundation for the 3D
filter. No estimator uses it yet.

### Conventions (fixed for the whole project)

| Item | Choice |
|---|---|
| World frame W | ENU: x east, y north, z up (right-handed) |
| Body frame B | FLU: x forward, y left, z up (right-handed) |
| Quaternion | Hamilton, scalar first: `q = [w, x, y, z]` |
| Meaning of an orientation | `v_W = R(q) v_B`: body → world. Columns of R = body axes in world coordinates |
| Composition | `R(p ⊗ q) = R(p) R(q)` (q applied first) |
| Gyro (body rate) update | `q ← q ⊗ Exp(ω_B dt)` (right multiplication) |
| Euler angles | display only; Z-Y-X, `R = Rz(yaw) Ry(pitch) Rx(roll)`; right-hand rule about FLU axes, so **positive pitch = nose down**, positive yaw = turn left |
| Uniqueness | q and −q are the same rotation; "unique" outputs use w ≥ 0 |

### Why quaternions

A rotation has 3 degrees of freedom. Euler angles use 3 numbers but break
at ±90° pitch (gimbal lock), where roll and yaw stop being separately
defined. Rotation matrices use 9 numbers, and rounding slowly makes them
non-orthogonal. A unit quaternion uses 4 numbers, has no singularity, and
is repaired by dividing by its length. Estimation uses quaternions;
Euler angles are only for showing results to people.

### The key formulas

Rotation by angle θ about unit axis n, and the exponential map from a
rotation vector φ = θ n:

```
Exp(φ) = [cos(θ/2), sin(θ/2) n]          θ = |φ|
Log(q) = θ n,  θ = 2 atan2(|v|, w),  after choosing w ≥ 0 (shortest rotation)
```

For |φ| below 1e-6 rad, both use Taylor series, so φ = 0 is exact and
tiny rotations keep full precision.

Hamilton product: `p ⊗ q = [pw qw − pv·qv, pw qv + qw pv + pv × qv]`.

Small-angle linearization, which the error-state filter relies on:

```
R(Exp(δθ)) ≈ I + [δθ]×        (error is second order in |δθ|)
```

Here `[a]×` is the cross-product (skew) matrix, `[a]× b = a × b`.

### Gravity and the accelerometer

An accelerometer measures *specific force*, the non-gravitational
acceleration, in the body frame:

```
f_B = Rᵀ (a_W − g_W),     g_W = [0, 0, −9.81] m/s²
```

At rest (`a_W = 0`) it reads `+9.81` along world-up, expressed in body
axes. The 3D filter inverts this: `a_W = R f_B + g_W`. An orientation
error δ leaves `2 g sin(δ/2) ≈ g δ` of gravity uncancelled: 0.171 m/s² for
1°, which is about 3× the accelerometer bias used in the bias experiments.
A test checks this number.

### How the conventions are pinned down

Rotation bugs usually come from mixing conventions, and they produce
answers that look plausible but are wrong. The tests therefore include
hand-computed cases:

* +90° about up sends east to north.
* A vehicle yawed to face north has forward = north and left = west.
* `qz90 ⊗ qx90` sends the left axis up; the reverse order sends it west.
* Positive pitch points the nose below the horizon.
* At rest, tilted, the accelerometer reads gravity on the expected axes.
* A body roll rate, while facing north, rolls about north rather than
  east (right multiplication).

They also check properties on many random rotations:

* R is orthonormal with determinant +1.
* `R(q) v` equals the sandwich `q ⊗ [0, v] ⊗ q*`.
* `R(p ⊗ q) = R(p) R(q)`.
* Matrix ↔ quaternion and Exp ↔ Log round trips, including near 180° and
  near 0.

Seven deliberately injected convention bugs were each caught:

* a partly transposed R;
* the JPL cross-product sign;
* the gyro applied in the world frame;
* the full angle used instead of the half angle;
* Log not returning the shortest rotation;
* a Shepperd branch sign;
* the Euler pitch sign.

The tests also found a real bug before commit: Euler extraction at exactly
±90° pitch divided ~0 by ~0. At gimbal lock it now sets roll = 0 and puts
the rotation into yaw.

## 15. 3D simulator and strapdown integration

Code: `simulation/trajectory3d.py`, `simulation/sensors3d.py`,
`simulation/scenario3d.py`, `estimation/strapdown.py`; config
`configs/sim3d_default.yaml`; tests `tests/python/test_sim3d.py`.

### Ground truth

Everything is analytic, as in 2D, so the answer key has no integration
error. Position is the 2D figure-eight plus a sinusoidal altitude.
Orientation comes from smooth roll, pitch and yaw profiles,
`R = Rz(yaw) Ry(pitch) Rx(roll)`. Orientation is prescribed independently of
the path, like a multirotor that can point anywhere; it is not a
coordinated-flight model.

The body-frame angular rate, which is what a perfect gyro reads, is exact
from the Euler-angle rates:

```
ωx = φ' − ψ' sin θ
ωy = θ' cos φ + ψ' sin φ cos θ
ωz = −θ' sin φ + ψ' cos φ cos θ
```

A test checks this against the rotation actually implied by the
quaternion, `Log(q(t−h)* ⊗ q(t+h)) / 2h`, to 1e-8 rad/s. The specific force
is `f_B = Rᵀ (a_W − g_W)`.

### Sensors

```
gyro:   ω_meas = ω_B + b_g + n_g        accel: f_meas = f_B + b_a + n_a
fix:    z = p_W + v,  v ~ N(0, diag(σh², σh², σv²))
```

Biases are constant or random walks; each source has its own random
stream. Default noise is the EuRoC ADIS16448 density from its
`sensor.yaml`, times √200 Hz. Samples are instantaneous values at the
sample time.

The initial attitude error is drawn as a body-frame rotation vector
`δθ ~ N(0, σ² I)` with `q_true = q_est ⊗ Exp(δθ)`. This is the same error
definition the error-state filter will use.

### Strapdown integration: why trapezoidal

One step uses the IMU samples at both ends of the interval:

```
q⁺ = q ⊗ Exp(½(ω_k + ω_{k+1}) dt)
a  = ½(R(q) f_k + R(q⁺) f_{k+1}) + g
v⁺ = v + a dt,     p⁺ = p + v dt + ½ a dt²
```

With **perfect** simulated IMU data at 200 Hz over 20 s:

| Scheme | Position error | Accuracy order |
|---|---|---|
| Hold sample k constant over the step (zero-order hold, as in the 2D filter) | 0.55 m | first: error halves when the rate doubles |
| Trapezoid (above) | ~0.1 mm | second: error quarters when the rate doubles; a test checks this |

The trapezoid is causal: the step to `t_{k+1}` runs when sample `k+1`
arrives.

### Closing the loop

The tests feed the simulated IMU back into the integrator:

* Perfect IMU plus the true start reproduces the truth: < 1 mm after 20 s,
  < 1e-6 rad attitude error.
* A roll-rate gyro bias `b` on a level, still IMU gives a y-drift of exactly
  `−g b t³/6`. This is the "tilt leaks gravity" effect, with the predicted
  sign and size (−1.635 m after 10 s for b = 1e-3 rad/s).
* An accelerometer bias gives `½ b t²`.

Ten deliberately injected bugs were each caught:

* gyro formula signs and terms;
* the gravity sign in the sensor and in the integrator;
* the specific force in the world frame instead of the body frame;
* zero-order hold instead of the trapezoid;
* the gyro rate not averaged;
* vertical noise on the wrong axis;
* the wrong initial std;
* the gyro sharing the accelerometer's random stream.

The last one first survived and led to a stronger independence test.

## 16. 3D error-state Kalman filter (ESKF)

Code: `estimation/eskf3d.py`; tests: `tests/python/test_eskf3d.py`;
experiment: `experiments/run_eskf3d.py`.

### Why an error-state filter

Orientation lives on a curved space (rotations), and its dynamics are
nonlinear. A plain linear Kalman filter on a quaternion would need 4
numbers for 3 degrees of freedom and a linearization that breaks for large
angles. The ESKF splits the problem:

* **Nominal state** `x = (p, v, q, b_a, b_g)`. It is propagated with the
  full nonlinear strapdown equations (§15) using bias-corrected IMU samples
  `f − b_a` and `ω − b_g`. No approximation is made here.
* **Error state** `δx = (δp, δv, δθ, δb_a, δb_g)`, 15 numbers, defined by

  ```
  p_true = p + δp     v_true = v + δv     q_true = q ⊗ Exp(δθ)
  b_true = b + δb
  ```

  `δθ` is a small body-frame rotation. Because the error stays small, its
  dynamics are linear, and an ordinary Kalman filter tracks its covariance
  P (15×15). Its mean is zero between updates, because every correction is
  folded back into the nominal state.

### Error dynamics

Linearize the strapdown equations around the nominal state, with
`f = f_m − b_a`, `ω = ω_m − b_g` and `R = R(q)`:

```
δp' = δv
δv' = −R [f]× δθ − R δb_a − R n_a          (a tilt error δθ mis-rotates f: gravity leak)
δθ' = −[ω]× δθ − δb_g − n_g                (gyro bias rotates the attitude error)
δb_a' = n_ba        δb_g' = n_bg
```

### Discrete transition F: derived from the actual step

Instead of approximating `F ≈ I + A dt`, F is obtained by differentiating
the exact trapezoidal step that the nominal state uses:

```
Φ        = Exp(ω dt)ᵀ                            attitude error carried through the rotation
δθ₁      = Φ δθ₀ − Jr(ω dt) dt δb_g              Jr ≈ I − [ω dt]×/2
δa       = −½(R₀[f₀]× δθ₀ + R₁[f₁]× δθ₁) − ½(R₀ + R₁) δb_a
δv₁      = δv₀ + δa dt
δp₁      = δp₀ + δv₀ dt + ½ δa dt²
```

A test compares F with a numerical Jacobian of the nonlinear step, by
perturbing each of the 15 error components and propagating. They agree to
1e-7 at dt = 5 ms. An earlier first-order version disagreed by about 2 %;
that motivated deriving F from the exact step.

### Process noise

The IMU noise is specified per sample, std σ at the IMU rate. Over one step:

* the velocity error gains variance `σ_a² dt²` per axis;
* the attitude error gains variance `σ_g² dt²` per axis.

The rotation R drops out because the noise is isotropic. The position terms
follow the same `B Bᵀ` structure as the 2D filter. Bias random walks add
`q² dt`.

Averaging two samples (trapezoid) correlates consecutive steps slightly.
The long-run variance still matches the per-sample model, and the measured
NEES confirms the filter is consistent (`experiments.md`).

### Position-fix update, injection and reset

```
y = z − p                      H = [I 0 0 0 0]     S = P_pp + R
K = P Hᵀ S⁻¹ (linear solve)    δx̂ = K y           P ← (I−KH) P (I−KH)ᵀ + K R Kᵀ   (Joseph)
inject:  p += δp̂, v += δv̂, q ← q ⊗ Exp(δθ̂), b += δb̂
reset:   P ← G P Gᵀ,  G = blockdiag(I, I, I − [δθ̂/2]×, I, I)
```

The reset Jacobian re-expresses the attitude error around the corrected
orientation. It is a small effect, but a test catches its sign.

### Observability: what position fixes can and cannot reveal

GPS measures only position. Everything else is learned through how errors
*couple* into position over time:

* **Tilt (roll and pitch)** is observable whenever the vehicle is
  accelerating, and even at rest. A tilt error mis-removes gravity
  (`R[f]× δθ` with `f ≈ +g up`), which produces horizontal drift.
* **Heading (yaw)** is observable only when there is horizontal
  acceleration. A heading error rotates `f`, and at rest the horizontal
  part of `f` is zero, so a heading error produces no drift. A test checks
  that, for a stationary vehicle, the yaw variance and the z gyro-bias
  variance do not shrink while roll and pitch do.
* **Biases** are observable through the drift they produce. The
  accelerometer bias separates from tilt only when the attitude changes.

### Error metrics for banked vehicles

The body-frame components of `δθ` are not "tilt" and "heading" when the
vehicle is banked: a heading error about world-vertical projects onto the
body x and y axes, about 29 % of it at 17° roll. An early test fell into
this trap. The evaluation therefore uses:

* **tilt**: the angle between the true and estimated "up" direction seen
  from the body;
* **heading**: the yaw difference.

The filter's predicted 1σ values for them come from projecting `P_θθ`
onto `u = Rᵀ e_z`:

```
σ_head² = uᵀ P_θθ u
σ_tilt² = tr(P_θθ) − uᵀ P_θθ u
```

### Not included (yet)

* Innovation gating and lockout recovery: the 2D versions carry over
  directly, with a 3-DOF χ² threshold.
* Earth rotation and gravity variation.
* Online time-offset or extrinsic calibration.
* A C++ port.

## 17. 3D gating and lockout recovery

Code: `gate`, `recovery_after`, `recovery_mode` and `huber_k` options of
`eskf3d.run_eskf` (`run_huber_eskf`); `linear_kf.chi2_3dof_quantile`; tests:
`tests/python/test_eskf3d_robust.py`.

### The gate in 3D

A position fix gives a 3D innovation, so `NIS = yᵀ S⁻¹ y` is χ² with 3
degrees of freedom when the filter is honest (mean 3). The χ²₃ CDF has a
closed form:

```
F(x) = erf(√(x/2)) − √(2x/π) e^(−x/2)
```

The gate threshold is its quantile at `innovation_gate_prob`, solved by
bisection: 0.999 → 16.27, and 0.95 → 7.815, the standard table value. As in
2D, a rejected fix is treated exactly like a missing fix.

### Why the 2D recovery (reset P) fails in 3D

The 2D remedy reset the covariance to its start-up value after N
consecutive rejections. In 3D this was measured to make lockout *worse*
(`experiments.md`). Inspecting a failing run showed two reasons:

1. **The reset shrinks the gate.** While fixes are being rejected, P grows
   on its own, which is the gate widening naturally. In the traced run, the
   position σ had grown from 1.4 m to 3.8 m. Resetting to the start-up
   value (1.4 m) made the gate *stricter* exactly when it needed to be
   wide.
2. **The reset erases correlations.** P0 is diagonal, so after the reset a
   position fix corrects position but not velocity, attitude or bias.
   Meanwhile the burst had corrupted the tilt by about 3°, so gravity
   leaked into the velocity, and the velocity error kept growing
   (3 → 7 m/s) between resets.

In 2D there is no attitude, and P0 happened to be large relative to the
velocity errors, so neither problem showed up.

### Suspend-the-gate recovery (adopted)

After N consecutive gate failures, assume the gate, not the fixes, is what
has failed. **Stop gating**, and apply fixes exactly like the plain filter
until one passes the gate on its own; then resume gating. P is not
modified.

Reasoning: the plain filter never locked out in any test, because good
fixes keep pulling it back, and its covariance correlations let position
corrections also fix velocity, attitude and biases. Suspension borrows that
behaviour only while it is needed. The cost: outliers that arrive during a
suspension are applied, as in the plain filter.

A test replays the stated decision rule on the recorded NIS values and
checks that every accept, reject and suspend decision matches.

### Huber weighting in 3D

Same rule as in 2D (§13): with `d = √NIS` of the fix and
`k = √χ²₃(huber_prob)` (2.80 at 0.95), the fix is applied with weight

```
w = min(1, k / d),   i.e. with noise  R / w
```

so its pull on the state is capped: for a large innovation, `R / w`
dominates `S`, the gain falls like `1/d` while the innovation grows like
`d`, and the correction levels off near what a `k`-sigma innovation would
give, however wrong the fix is. Nothing is rejected, so there is no streak and
nothing to lock out. The recorded NIS and `S` use the nominal `R`.

The weakness is in the covariance. Down-weighting treats the fix as an
honest measurement that is merely noisier. An outlier is not noisier, it is
*biased*, so the remaining pull is a systematic error that P is never told
about, while P still shrinks after the update. With frequent outliers the
filter therefore becomes overconfident (measured in `experiments.md`).

## 18. Real data: static alignment, noise tuning by NIS, and heading

Code: `estimation/alignment.py`, `datasets/euroc.py`,
`datasets/euroc_scenario.py`, `experiments/run_euroc.py`; tests:
`tests/python/test_euroc.py`.

### Static alignment (start-up, IMU only)

While the vehicle is at rest, the accelerometer measures only the reaction
to gravity plus its errors, and the gyroscope measures only its bias (Earth
rotation, 7.3e-5 rad/s, is far below a MEMS gyro bias). Over a window of
`n` still samples:

```
u_b  = mean(f) / |mean(f)|     world-up seen from the body  -> roll and pitch
b_g  = mean(w)                 gyro bias, std ≈ σ_w / √n
```

The window is rejected if the gyro std exceeds 0.02 rad/s per axis or
`| |mean f| − g |` exceeds 0.3 m/s² (the vehicle is not still).

**What alignment cannot do.**

* **Accelerometer bias looks exactly like tilt at rest.** A bias component
  `b⊥` perpendicular to gravity tilts the measured "up" by about
  `|b⊥| / g`. On MH_01 the reference accelerometer bias (0.14 m/s²) gives
  0.8°, which is the initial tilt error measured. The accelerometer bias is
  therefore initialized to zero with a wide prior (0.2 m/s²) and learned in
  flight.
* **Heading is invisible at rest** without a magnetometer or a
  navigation-grade gyro. It must come from an external aid.

### TRIAD: attitude from "up" and "north"

Given world-up `u_b` (trusted exactly) and an approximate world-north `n_b`,
both seen from the body:

```
e_b = normalize(n_b × u_b)        east
n_b' = u_b × e_b                  north, made exactly perpendicular to up
R (body → world) has rows e_b, n_b', u_b
```

Only the part of `n_b` perpendicular to `u_b` matters, so it sets heading
alone. On EuRoC, the heading aid is modelled as the reference heading with
a random error `δψ ~ N(0, σ²)` about world-vertical:
`q₀ = Exp([0, 0, δψ]) ⊗ q_TRIAD`. This leaves the IMU-derived tilt
untouched, which a test checks.

### Tuning IMU noise with NIS (no reference needed)

Datasheet noise densities describe a sensor on a bench. On a multirotor,
motor vibration adds broadband noise: at rest with motors spinning, the
EuRoC accelerometer std was 1.5–2× the datasheet value. A filter given the
datasheet value is overconfident.

NIS needs only the filter's own innovation and covariance:

```
NIS_k = y_kᵀ S_k⁻¹ y_k,    E[NIS] = 3 for 3D fixes when the filter is honest
```

The white-noise stds are scaled by `k ∈ {1, 2, 4, 8, 16}`, and the `k`
whose pooled NIS over all fixes is closest to 3 (in log ratio) is chosen.
NEES, which needs the reference, is used only to *check* that choice
afterwards.

Caveat: here NIS is a weak signal. `S = P_pp + R`, and the 1–1.5 m fix noise
`R` dominates, so NIS moves only from 3.55 to 2.82 over a 16× change in IMU
noise (NEES moves from 31 to 6).

### Heading error about world-vertical

Euler yaw is a poor heading metric for the EuRoC IMU, whose x axis points
nearly up (pitch about −70°). Near pitch ±90° the Z-Y-X angles mix yaw and
roll: a rotation about the near-vertical body x axis is booked as roll and
leaves yaw unchanged. The physical heading error is the rotation about
world-vertical:

```
δψ = [Log(q_true ⊗ q_est*)]_z
```

Its filter-predicted variance is `u_bᵀ P_θθ u_b`, with `u_b` the world-up
in body coordinates, since `δθ` is a body-frame error and
`[R δθ]_z = u_b · δθ`.

### Synthetic position aiding on real data

The fixes are `z = p_ref(t) + ν`, with `ν ~ N(0, diag(σ_h², σ_h², σ_v²))`,
on every 200th IMU timestamp. The reference is resampled onto the IMU grid
by linear interpolation, with slerp for attitude; it is sampled at 200 Hz,
so no interpolation spans more than 5 ms. The fixes are generated from the
reference, but their errors are independent of it. The estimator never sees
the reference itself, only these noisy samples.


## 19. Camera model and epipolar geometry

### Pinhole camera with radial-tangential distortion

Camera frame: x right, y down, z forward. A point `X_C = (X, Y, Z)` with
`Z > 0` has normalized coordinates `x = X/Z`, `y = Y/Z`. The lens bends
rays; EuRoC (and OpenCV) model that on the normalized plane:

```
r² = x² + y²
x_d = x (1 + k₁r² + k₂r⁴) + 2p₁xy + p₂(r² + 2x²)
y_d = y (1 + k₁r² + k₂r⁴) + p₁(r² + 2y²) + 2p₂xy
u = f_x x_d + c_x,    v = f_y y_d + c_y
```

`k₁ < 0` is barrel distortion (EuRoC: k₁ = −0.283, so straight lines bow
outwards near the edges). Going back from a pixel to a ray needs the inverse
of the distortion, which has no closed form. It is found by Newton's method
on the 2×2 system `d(x) = x_d`, starting from `x = x_d`, with the analytic
Jacobian of `d`. A result is accepted only if re-distorting it reproduces
`x_d` to 1e-10 and the mapping there is orientation-preserving (positive
Jacobian determinant and radial factor). The second condition rejects
mirrored solutions beyond a "fold", where a strongly negative `k₁` makes
the distorted radius decrease with `r`. The EuRoC coefficients have no
fold: `1 + 3k₁r² + 5k₂r⁴` has no real root.

### Camera on the vehicle

`T_BS` in each camera's `sensor.yaml` maps camera coordinates into the body
(IMU) frame: `x_B = R_BC x_C + p_BC`. With a body pose `(R_WB, p_WB)` from the
reference, the camera pose is

```
R_WC = R_WB R_BC,     p_WC = p_WB + R_WB p_BC
```

### Epipolar constraint

Seen from two camera poses 1 and 2, with pose 1 expressed in pose 2 as
`x_C2 = R x_C1 + t` (`R = R_WC2ᵀ R_WC1`, `t = R_WC2ᵀ (p_WC1 − p_WC2)`), a
static point's homogeneous rays `f₁ = (x₁, y₁, 1)`, `f₂` satisfy

```
f₂ᵀ E f₁ = 0,     E = [t]ₓ R
```

Reason: `Z₂ f₂ = R Z₁ f₁ + t`. Take the cross product with `t` and then the
dot product with `f₂`; the `t` term and the left side vanish. Geometrically,
the point in image 2 must lie on the line where the plane through both
camera centres and the point cuts image 2 (the epipolar line).

The constraint says nothing about where along that line the point lies, and
with `t = 0` (rotation only) `E = 0` and it says nothing at all. Pairs with
less than 5 cm of camera translation are skipped.

### Sampson distance

`f₂ᵀ E f₁` has no useful unit. The Sampson distance is its first-order
conversion into image distance:

```
d = |f₂ᵀ E f₁| / √((E f₁)₁² + (E f₁)₂² + (Eᵀ f₂)₁² + (Eᵀ f₂)₂²)
```

It is approximately the total distance the two image points must move,
perpendicular to their epipolar lines, to satisfy the constraint exactly.
Multiplied by the focal length it is in pixels. Example: for a pure
sideways translation `t = (1, 0, 0)` and `R = I`, the constraint is
`y₁ = y₂` and `d = |y₁ − y₂| / √2`.

### What the check tests, and what it cannot

The error is near zero only if the intrinsics, the distortion, the
extrinsics, the reference poses, the clock alignment and the tracks are
all right. So:

* **Stereo** (`cam0` vs `cam1` at the same instant) uses `R_BC`, `p_BC` of
  both cameras and nothing else: a calibration check.
* **Temporal** (one camera, frames 0.25 s apart) adds the reference poses
  and their timing. Shifting the reference clock by `Δ` adds an error that
  grows with `|Δ|`; the minimum over `Δ` estimates the residual clock
  offset.
* **Body-attitude offset.** If the reference attitude carries a constant
  body-frame error, `q_ref = q_true ⊗ Exp(−δ)`, the `δ` that minimizes the
  (robust) error estimates it. Only `R_ref Exp(δ) R_BC` enters, so a
  reference offset and an extrinsic error look the same within one flight;
  two flights that share one byte-identical camera calibration separate
  them.

The fit minimizes the mean of `min(d, 2 px)` (so wrong tracks count, but
boundedly) by coordinate descent over the three components of `δ`.

## 20. MSCKF: camera features as filter measurements

Implemented in `estimation/msckf.py`, after Mourikis & Roumeliotis, "A
Multi-State Constraint Kalman Filter for Vision-aided Inertial Navigation"
(ICRA 2007). It adds camera updates to the 15-state error-state filter of
§16, which is unchanged for the IMU.

### State: the IMU state plus a window of past poses

```
x = (p, v, q, b_a, b_g,  (p₁, q₁), …, (p_N, q_N))
δx = (δp, δv, δθ, δb_a, δb_g,  (δp₁, δθ₁), …, (δp_N, δθ_N))      15 + 6N numbers
```

Each `(pᵢ, qᵢ)` is a **clone**: a copy of the body pose at a recent image
time, with the same error definition as the IMU pose (`p_true = p + δp`,
`q_true = q ⊗ Exp(δθ)`, δθ in the body frame). Clones do not move, so
during prediction

```
P_II ← F P_II Fᵀ + Q        (the IMU block, as in §16)
P_IC ← F P_IC               (IMU-clone cross-covariance)
P_CC unchanged
```

**New image.** The current pose is cloned. With `J` (6 × dim) selecting
`(δp, δθ)` from the error state,

```
P ← [ P     P Jᵀ  ]
    [ J P   J P Jᵀ ]
```

so the new clone starts fully correlated with the current IMU pose.

### One feature: residual and Jacobians

A static point `p_f` (world) seen by clone `i` at undistorted normalized
coordinates `zᵢ` (§19). With the clone's body pose `(R, p)`, the camera
extrinsics `(R_BC, p_BC)` and

```
u   = Rᵀ (p_f − p)                 point in the body frame
p_C = R_BCᵀ (u − p_BC) = (X, Y, Z)  point in the camera frame
h   = (X/Z, Y/Z)
```

the residual is `rᵢ = zᵢ − h`. Perturbing the clone, `R → R Exp(δθ)` gives
`Rᵀ → (I − [δθ]×) Rᵀ`, so `u → u − Rᵀ δp + [u]× δθ`. With
`J_h = (1/Z) [[1, 0, −X/Z], [0, 1, −Y/Z]]`:

```
∂h/∂δp   = −J_h R_BCᵀ Rᵀ
∂h/∂δθ   =  J_h R_BCᵀ [u]×
∂h/∂p_f  =  J_h R_BCᵀ Rᵀ
```

(checked against central differences in `tests/python/test_msckf.py`).

`p_f` is found by **triangulation** from the current clone estimates: a
linear start (the point closest to all viewing rays, solving
`Σ (I − d dᵀ)(p − c) = 0` for rays `d` from camera centres `c`), then
Gauss-Newton on the reprojection error. A feature is skipped if the angle
between its rays (camera rotation removed) is below 1°, or any depth is
outside [0.2, 200] m: its depth is then too uncertain to linearize around.

### Removing the feature from the residual (null-space projection)

Stacking the `M` observations of one feature:

```
r ≈ H_x δx + H_f δp_f + n,      n ~ N(0, σ² I),   r ∈ ℝ²ᴹ
```

`δp_f` is not in the state, and `p_f` was computed from the same clones,
so it cannot be treated as known. Let `A` (2M × (2M − 3)) be an
orthonormal basis of the left null space of `H_f` (`Aᵀ H_f = 0`,
`Aᵀ A = I`; from a full QR decomposition of `H_f`). Then

```
r_o = Aᵀ r ≈ (Aᵀ H_x) δx + Aᵀ n,      Aᵀ n ~ N(0, σ² I)
```

depends only on the state. Geometrically: of the `2M` numbers, 3 are used
up by the point's position; the other `2M − 3` say whether the clone
poses are consistent with *some* single point.

`σ` is the pixel noise divided by the focal length `f_x`. Lens distortion
makes the true normalized noise slightly larger near the image edges; this
is ignored.

### Gate, update, and the window

**Gate per feature.** `d² = r_oᵀ (H_o P H_oᵀ + σ² I)⁻¹ r_o` is χ² with
`2M − 3` degrees of freedom for a good track and an honest filter.
Features above the 0.99 quantile are rejected. The quantile for any DOF
comes from the regularized incomplete gamma function (series below
`x/2 < k/2 + 1`, continued fraction above), inverted by bisection.

**Update.** All accepted features are stacked. If there are more rows than
states, `H = Q₁ R₁` (thin QR) and the update uses `R₁` and `Q₁ᵀ r`
instead: the same information in at most `dim(P)` rows, with the noise
still `σ² I`. Then the usual gain, Joseph-form covariance, injection into
the IMU state **and** every clone, and the reset Jacobian of §16 applied to
each attitude block.

**Window.** At most `N` clones. A feature is used when its track ends; when
clone `N + 1` arrives, every feature seen in the oldest clone is used, and
the oldest clone's rows and columns are deleted from `P`. Used features are
forgotten, so no observation is used twice.

### Standing still: the image-based zero-velocity update

With no translation there is no parallax, every feature fails the 1° test,
and the camera gives no updates at all: the IMU drifts freely. If the
median image motion of the tracked features between consecutive frames
stays below `zupt_max_disparity_px` for `zupt_min_frames` frames in a row,
the vehicle is taken to be at rest and

```
z = 0 = v + n,    n ~ N(0, σ_v² I),    H = [0  I  0 …]
```

is applied. The decision uses only the images. One still frame is not
enough: a vehicle moving slowly past distant walls produces single frames
with very little image motion (measured on MH_01, see `experiments.md`).

### Stereo: a second camera

A second camera fixed to the body (mounting `R_BC'`, `p_BC'`) sees the same
feature at the same instant. Its view is one more 2-row measurement of the
same clone, with the same formulas and its own mounting:

```
u = R_WBᵀ (p_f - p_WB),    p_C' = R_BC'ᵀ (u - p_BC'),    h' = (X'/Z', Y'/Z')
∂h'/∂dp = -J' R_BC'ᵀ R_WBᵀ,    ∂h'/∂dθ = J' R_BC'ᵀ [u]x,    ∂h'/∂p_f = J' R_BC'ᵀ R_WBᵀ
```

A feature seen in `M` clones, `K` of them also by the second camera, gives
`2(M + K)` rows and `2(M + K) - 3` constraints after the null-space
projection. Noise is `pixel_std` pixels in each camera, i.e. `pixel_std / fx`
in that camera's normalized units; second-camera rows are multiplied by
`fx' / fx` so that every row has the same noise `σ = pixel_std / fx` and the
projection keeps it at `σ² I`. Triangulation uses all `M + K` rays.

What this adds: the two cameras are `b` apart (EuRoC: 11 cm), so a feature
has parallax `≈ b / depth` even when the vehicle does not move (1° at 6.3 m).
Its depth is then known from one instant, and a stationary vehicle's
clones are constrained relative to each other: **stereo observes
velocity at rest**, which one camera cannot. Rotating or shifting the
whole world still changes no image, so heading and absolute position stay
unobservable, and the observability constraint applies to the second
camera's rows unchanged (the blind directions are written in terms of the
body clone, not the camera).

Matching (real images): each tracked left feature is searched for in the
right image by KLT with a forward-backward check, then kept only if it
satisfies the calibrated epipolar constraint `x'ᵀ E x = 0`,
`E = [t]x R` with `(R, t)` the left camera's pose seen from the right camera, to
within `max_epipolar_px` (Sampson distance, §19).

### What the camera can and cannot tell the filter

Moving or rotating the whole world about the vertical changes no image,
and gravity fixes only the vertical. So **absolute position (3) and heading
(1) are unobservable**: their errors keep their initial size and grow with
IMU drift. Tilt, velocity and the biases are observable (given enough
motion). The filter's own covariance for these directions must therefore
keep growing.

A known weakness of the standard form: it linearizes each Jacobian at the
latest estimate, and estimates of the same quantity at different times
differ. That breaks the exact unobservability of heading in the linearized
model, and the filter gains spurious heading information and becomes
overconfident in heading (measured on EuRoC: heading NEES 23 to 311, ideal 1).

### Keeping heading unobservable (observability constraint)

Write the two blind directions as error-state vectors. Rotating the whole
world by a small angle `a` about gravity `g` changes every estimate, and
the error state changes by `a N`, with (body-frame `δθ`, so the attitude
part is gravity seen from the body):

```
IMU:      N_I = [ -[p]x g ;  -[v]x g ;  Rᵀ g ;  0 ;  0 ]      (dp, dv, dθ, b_a, b_g)
clone i:  N_i = [ -[p_i]x g ;  R_iᵀ g ]                      (dp_i, dθ_i)
feature:  N_f = -[p_f]x g
```

Shifting the world by `t` changes every position by `t` and nothing else.
For the true system no measurement sees these changes, and propagation
turns `N` at one time into `N` at the next. The fix (Hesch et al., 2014;
the form used by the open MSCKF-VIO) enforces both properties exactly in
the linearized filter, at fixed linearization points:

* **Linearization points.** The IMU part uses the *propagated* estimate of
  each step (before any update). Each clone keeps the pose it had when it
  was taken, even after later updates move it.
* **Prediction.** `F` must satisfy `F N_I(old) = N_I(new)`. The position and
  velocity blocks already do (`F_pp = F_vv = I`, `F_pv = dt I`), so set
  `F_θθ = R_newᵀ R_old` and change `F_vθ`, `F_pθ` by the smallest amount
  (Frobenius norm) that makes, with `u = R_oldᵀ g`,

  ```
  F_vθ u = [v_old - v_new]x g,        F_pθ u = [p_old + v_old dt - p_new]x g
  ```

  The smallest change to a matrix `A` that gives `A u = w` is
  `A - (A u - w) uᵀ / (uᵀ u)`.
* **Camera rows.** A world shift must be invisible, so `H_f = -H_p` (this
  already holds for the true Jacobians). A world rotation must be invisible:
  using `H_f = -H_p`, `H_p (-[p_i]x g) + H_θ R_iᵀ g + H_f (-[p_f]x g) = 0`
  becomes `[H_p  H_θ] u_i = 0` with `u_i = ([p_f - p_i]x g ; R_iᵀ g)`. Each
  observation's 2x6 block is changed minimally to satisfy it, and `H_f`
  follows. At the linearization point the true Jacobians already satisfy
  it (a test checks the adjustment is then a no-op); it only matters after
  a clone has been corrected.

Then every camera row obeys `H N = 0`, so updates add no information along
`N`, and `F` carries `N` forward. Tests check both identities to round-off
and that the unconstrained filter violates them.

**Limitation (measured).** The blind directions are computed from the
filter's own estimates. If those start far off, the directions are wrong
too and some real tilt information is thrown away: in simulation, with a 3°
initial attitude error the constrained filter corrects tilt more slowly and
is overconfident in tilt for about 20 s (squared tilt error over its own
variance up to 49, ideal about 1) before
recovering. With 0.6° it behaves like the standard filter. On EuRoC the
start is an at-rest alignment (tilt known to about 0.1°), where it helps.

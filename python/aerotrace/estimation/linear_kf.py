"""Generic linear Kalman filter machinery shared by every 2D filter variant.

A filter variant is defined by a :class:`MotionModel` - its state dimension
and its discrete matrices ``F, B, Q`` for a step of length ``dt`` - plus the
measurement matrix ``H``. Everything else (prediction, correction, causal
replay over a sensor stream, outage handling, diagnostics) is identical for
all variants and lives here, so it is written and tested once.

Equations (see ``docs/estimation_math.md``)::

    predict:  x = F x + B u              P = F P F^T + Q
    update:   y = z - H x                S = H P H^T + R
              K = P H^T S^-1  (via linear solve)
              x = x + K y                P = (I-KH) P (I-KH)^T + K R K^T   (Joseph)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from aerotrace.types import (
    NS_PER_S,
    EstimateHistory,
    FloatArray,
    ImuStream,
    PositionFixStream,
)

MEAS_DIM = 2


class MotionModel(Protocol):
    """Discrete-time linear motion model driven by the accelerometer."""

    state_dim: int
    H: FloatArray  # (2, state_dim) measurement matrix

    def matrices(self, dt: float) -> tuple[FloatArray, FloatArray, FloatArray]:
        """Return ``(F, B, Q)`` for a step of ``dt`` seconds."""
        ...


def symmetrize(P: FloatArray) -> FloatArray:
    """Remove floating-point asymmetry (P is symmetric in exact arithmetic)."""
    return 0.5 * (P + P.T)


def check_state(x: FloatArray, P: FloatArray, n: int) -> None:
    if x.shape != (n,) or P.shape != (n, n):
        raise ValueError(f"expected x ({n},) and P ({n}, {n}), got {x.shape} and {P.shape}")
    if not (np.all(np.isfinite(x)) and np.all(np.isfinite(P))):
        raise ValueError("state or covariance contains non-finite values")


def predict_step(
    x: FloatArray, P: FloatArray, u: FloatArray, F: FloatArray, B: FloatArray, Q: FloatArray
) -> tuple[FloatArray, FloatArray]:
    """``x = F x + B u``,  ``P = F P F^T + Q``."""
    check_state(x, P, F.shape[0])
    if u.shape != (B.shape[1],) or not np.all(np.isfinite(u)):
        raise ValueError(f"u must be a finite ({B.shape[1]},) array")
    return F @ x + B @ u, symmetrize(F @ P @ F.T + Q)


@dataclass(frozen=True)
class UpdateResult:
    """Output of one measurement update, including diagnostics.

    Attributes:
        x: corrected state.
        P: corrected covariance.
        innovation: (2,) residual ``z - H x_pred`` (m).
        S: (2, 2) innovation covariance ``H P_pred H^T + R`` (m^2).
        K: (n, 2) Kalman gain.
    """

    x: FloatArray
    P: FloatArray
    innovation: FloatArray
    S: FloatArray
    K: FloatArray


def update_step(
    x_pred: FloatArray, P_pred: FloatArray, z: FloatArray, R: FloatArray, H: FloatArray
) -> UpdateResult:
    """Kalman correction with a linear-solve gain and the Joseph covariance form.

    Gain via a linear solve: ``K S = P_pred H^T``; transposing and using the
    symmetry of S and P_pred, ``S K^T = H P_pred``, so ``K = solve(S, H P_pred).T``.
    """
    n = H.shape[1]
    check_state(x_pred, P_pred, n)
    if z.shape != (MEAS_DIM,) or not np.all(np.isfinite(z)):
        raise ValueError("z must be a finite (2,) array")
    if R.shape != (MEAS_DIM, MEAS_DIM) or not np.allclose(R, R.T):
        raise ValueError("R must be a symmetric (2, 2) array")
    if np.any(np.linalg.eigvalsh(R) <= 0.0):
        raise ValueError("R must be positive definite")

    innovation = z - H @ x_pred
    S = symmetrize(H @ P_pred @ H.T + R)
    K = np.linalg.solve(S, H @ P_pred).T
    x = x_pred + K @ innovation
    I_KH = np.eye(n) - K @ H
    P = symmetrize(I_KH @ P_pred @ I_KH.T + K @ R @ K.T)
    return UpdateResult(x=x, P=P, innovation=innovation, S=S, K=K)


def innovation_stats(
    x_pred: FloatArray, P_pred: FloatArray, z: FloatArray, R: FloatArray, H: FloatArray
) -> tuple[FloatArray, FloatArray, float]:
    """Innovation ``y``, its covariance ``S`` and ``NIS = y^T S^-1 y`` (no update).

    NIS is the innovation's squared Mahalanobis length. For an honest filter
    and a good measurement it is chi-squared with 2 degrees of freedom (mean
    2); a value far in the tail means the measurement disagrees with the
    prediction much more than the filter's uncertainty allows.
    """
    y = z - H @ x_pred
    S = symmetrize(H @ P_pred @ H.T + R)
    return y, S, float(y @ np.linalg.solve(S, y))


def chi2_2dof_quantile(prob: float) -> float:
    """Quantile of chi-squared with 2 DOF: ``-2 ln(1 - prob)`` (closed form)."""
    if not 0.0 < prob < 1.0:
        raise ValueError("prob must be in (0, 1)")
    return float(-2.0 * np.log1p(-prob))


def chi2_3dof_cdf(x: float) -> float:
    """CDF of chi-squared with 3 DOF: ``erf(sqrt(x/2)) - sqrt(2x/pi) exp(-x/2)``."""
    import math

    if x <= 0.0:
        return 0.0
    return math.erf(math.sqrt(x / 2.0)) - math.sqrt(2.0 * x / math.pi) * math.exp(-x / 2.0)


def chi2_3dof_quantile(prob: float) -> float:
    """Quantile of chi-squared with 3 DOF (3D innovations), by bisection on the
    closed-form CDF to full double precision. e.g. 0.999 -> 16.266."""
    if not 0.0 < prob < 1.0:
        raise ValueError("prob must be in (0, 1)")
    lo, hi = 0.0, 1.0
    while chi2_3dof_cdf(hi) < prob:
        hi *= 2.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if chi2_3dof_cdf(mid) < prob:
            lo = mid
        else:
            hi = mid
        if hi - lo <= 1e-15 * hi:
            break
    return 0.5 * (lo + hi)


def fix_indices(imu: ImuStream, fixes: PositionFixStream) -> np.ndarray:
    """Map each fix to the IMU sample with the identical timestamp.

    Timing policy: every fix must coincide exactly with an IMU sample time
    (integer-ns equality). Anything else is rejected loudly rather than
    silently snapped to a nearby sample.
    """
    idx = np.searchsorted(imu.t_ns, fixes.t_ns)
    ok = (idx < imu.t_ns.size) & (imu.t_ns[np.minimum(idx, imu.t_ns.size - 1)] == fixes.t_ns)
    if not np.all(ok):
        bad = fixes.t_ns[~ok][:5]
        raise ValueError(f"position fix timestamps not on the IMU grid (first few, ns): {bad.tolist()}")
    return idx


def replay(
    imu: ImuStream,
    fixes: PositionFixStream | None,
    x0: FloatArray,
    P0: FloatArray,
    model: MotionModel,
    R: FloatArray,
    label: str,
    gate_threshold: float | None = None,
    recovery_after: int | None = None,
    huber_k: float | None = None,
) -> EstimateHistory:
    """Replay a sensor stream through predict/update and record the history.

    Processing order at each IMU timestamp ``t_k``:

    1. (k > 0) **predict** from ``t_{k-1}`` to ``t_k`` using
       ``u = imu.accel[k-1]`` and ``dt = t_k - t_{k-1}``. The sample taken at
       the *start* of an interval drives that interval (zero-order hold), so
       the filter is causal; the final IMU sample is never used.
    2. **update** if a fix exists at exactly ``t_k``; otherwise skip the update
       entirely - the covariance keeps the growth from prediction and is never
       reset artificially.

    ``dt`` is recomputed every step (irregular spacing is handled exactly) and
    the model matrices are cached per distinct ``dt``.

    Optional robustness to bad fixes (all off by default = plain filter):

    * **Innovation gating** (``gate_threshold``): before applying a fix,
      compute ``NIS = y^T S^-1 y``. If ``NIS > gate_threshold`` the fix is
      rejected - treated exactly like a missing fix (no update; the
      covariance keeps growing) - and flagged in ``rejected``.
    * **Lockout recovery** (``recovery_after = N``, needs a gate): count
      consecutive fixes that fail the gate. When the N-th one in a row fails,
      assume the *filter* is wrong rather than the fixes: reset the
      covariance to the start-up covariance ``P0`` (the state is kept) and
      apply that fix. Flagged in ``recovered``. Outages do not reset the
      count; any accepted fix does.
    * **Huber down-weighting** (``huber_k``, no gate): with Mahalanobis
      distance ``d = sqrt(NIS)``, apply every fix with weight
      ``w = min(1, huber_k / d)``, i.e. with noise ``R / w``. Ordinary fixes
      (``d <= huber_k``) are used normally; surprising ones count less, and
      their pull on the estimate is bounded - but never zero, so a lost
      filter is always pulled back.

    ``weight`` records 1 (applied), 0 (rejected) or ``w`` per available fix.
    """
    n_steps = imu.t_ns.size
    n = model.state_dim
    check_state(np.asarray(x0), np.asarray(P0), n)
    if gate_threshold is not None and not gate_threshold > 0.0:
        raise ValueError("gate_threshold must be > 0 (or None to disable gating)")
    if recovery_after is not None and (gate_threshold is None or recovery_after < 1):
        raise ValueError("recovery_after must be >= 1 and requires a gate_threshold")
    if huber_k is not None and (gate_threshold is not None or not huber_k > 0.0):
        raise ValueError("huber_k must be > 0 and cannot be combined with a gate")

    fix_at = np.full(n_steps, -1, dtype=np.int64)
    if fixes is not None and len(fixes) > 0:
        fix_at[fix_indices(imu, fixes)] = np.arange(len(fixes))

    xs = np.empty((n_steps, n))
    Ps = np.empty((n_steps, n, n))
    updated = np.zeros(n_steps, dtype=bool)
    innovations = np.full((n_steps, MEAS_DIM), np.nan)
    Ss = np.full((n_steps, MEAS_DIM, MEAS_DIM), np.nan)
    nis = np.full(n_steps, np.nan)
    rejected = np.zeros(n_steps, dtype=bool)
    weight = np.full(n_steps, np.nan)
    recovered = np.zeros(n_steps, dtype=bool)

    x = np.array(x0, dtype=np.float64)
    P = np.array(P0, dtype=np.float64)
    P_reset = np.array(P0, dtype=np.float64)
    cache: dict[int, tuple[FloatArray, FloatArray, FloatArray]] = {}
    streak = 0  # consecutive fixes that failed the gate

    for k in range(n_steps):
        if k > 0:
            dt_ns = int(imu.t_ns[k] - imu.t_ns[k - 1])
            mats = cache.get(dt_ns)
            if mats is None:
                mats = cache[dt_ns] = model.matrices(dt_ns / NS_PER_S)
            x, P = predict_step(x, P, imu.accel[k - 1], *mats)

        j = fix_at[k]
        if j >= 0:
            z = fixes.position[j]  # type: ignore[union-attr]
            if gate_threshold is not None:
                y, S, d2 = innovation_stats(x, P, z, R, model.H)
                if d2 > gate_threshold:
                    streak += 1
                    if recovery_after is not None and streak >= recovery_after:
                        # The filter keeps disagreeing with every fix: assume it is
                        # the one that is lost. Back to start-up uncertainty.
                        P = P_reset.copy()
                        recovered[k] = True
                        streak = 0
                    else:
                        rejected[k] = True
                        innovations[k], Ss[k], nis[k], weight[k] = y, S, d2, 0.0
                        xs[k] = x
                        Ps[k] = P
                        continue
                else:
                    streak = 0
                if recovered[k]:
                    res = update_step(x, P, z, R, model.H)
                    x, P = res.x, res.P
                    updated[k] = True
                    innovations[k], Ss[k], nis[k], weight[k] = y, S, d2, 1.0  # NIS that failed
                    xs[k] = x
                    Ps[k] = P
                    continue
            if huber_k is not None:
                y, S, d2 = innovation_stats(x, P, z, R, model.H)
                d = float(np.sqrt(d2))
                w = 1.0 if d <= huber_k else huber_k / d
                res = update_step(x, P, z, R / w, model.H)
                x, P = res.x, res.P
                updated[k] = True
                innovations[k], Ss[k], nis[k], weight[k] = y, S, d2, w  # nominal S
                xs[k] = x
                Ps[k] = P
                continue
            res = update_step(x, P, z, R, model.H)
            x, P = res.x, res.P
            updated[k] = True
            innovations[k] = res.innovation
            Ss[k] = res.S
            nis[k] = float(res.innovation @ np.linalg.solve(res.S, res.innovation))
            weight[k] = 1.0

        xs[k] = x
        Ps[k] = P

    return EstimateHistory(
        label=label, t_ns=imu.t_ns.copy(), x=xs, P=Ps,
        updated=updated, innovation=innovations, S=Ss, nis=nis, rejected=rejected,
        weight=weight, recovered=recovered,
    )

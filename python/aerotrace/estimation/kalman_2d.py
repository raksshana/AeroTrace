"""Linear 2D Kalman filter, implemented from first principles with NumPy.

State, input and measurement (frame x = east, y = north; SI units)::

    x = [px, py, vx, vy]^T       state           (m, m, m/s, m/s)
    u = [ax, ay]^T               accelerometer   (m/s^2), world frame
    z = [px_meas, py_meas]^T     position fix    (m)

The full derivation of every matrix below is in ``docs/estimation_math.md``.
In short:

* **Motion model.** Holding acceleration constant over a step of length dt,
  the exact kinematics are ``p+ = p + v dt + 1/2 a dt^2`` and ``v+ = v + a dt``,
  i.e. ``x+ = F x + B u``.
* **Process noise.** The accelerometer reading is ``u = a_true + w`` with
  ``w ~ N(0, sigma_a^2 I)`` held over the step, so the state picks up the error
  ``B w``. Its covariance is ``Q = B (sigma_a^2 I) B^T`` - derived from the
  sensor model, not an arbitrary tuning matrix.
* **Correction.** Standard Kalman update; the gain is computed with a linear
  solve rather than an explicit inverse of S, and the covariance with the
  Joseph form, which stays symmetric positive semi-definite in floating point.

The public step functions (:func:`predict`, :func:`update`) are pure: they
take arrays and return new arrays, which makes them easy to test in isolation
and to port line-by-line to C++ later.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from aerotrace.config import FilterConfig
from aerotrace.types import (
    NS_PER_S,
    EstimateHistory,
    EstimatorInputs,
    FloatArray,
    ImuStream,
    InitialEstimate,
    PositionFixStream,
)

STATE_DIM = 4
MEAS_DIM = 2

#: Measurement matrix: a position fix observes px and py directly.
H: FloatArray = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]])
H.setflags(write=False)


# ---------------------------------------------------------------------------
# Model matrices
# ---------------------------------------------------------------------------

def transition_matrices(dt: float) -> tuple[FloatArray, FloatArray]:
    """State-transition matrix F and input matrix B for a step of ``dt`` seconds.

    ::

        F = [[1, 0, dt, 0 ],      B = [[dt^2/2, 0     ],
             [0, 1, 0,  dt],           [0,      dt^2/2],
             [0, 0, 1,  0 ],           [dt,     0     ],
             [0, 0, 0,  1 ]]           [0,      dt    ]]
    """
    if not (np.isfinite(dt) and dt > 0.0):
        raise ValueError(f"dt must be finite and > 0, got {dt}")
    F = np.eye(STATE_DIM)
    F[0, 2] = F[1, 3] = dt
    B = np.array([[0.5 * dt**2, 0.0], [0.0, 0.5 * dt**2], [dt, 0.0], [0.0, dt]])
    return F, B


def process_noise(dt: float, accel_std: float) -> FloatArray:
    """Process-noise covariance ``Q = B (accel_std^2 I) B^T``.

    Written out, per axis (position/velocity block)::

        sigma^2 * [[dt^4/4, dt^3/2],
                   [dt^3/2, dt^2  ]]

    The off-diagonal term is non-zero because the *same* acceleration error
    perturbs both position and velocity: the errors are correlated.
    """
    if not (np.isfinite(accel_std) and accel_std >= 0.0):
        raise ValueError(f"accel_std must be finite and >= 0, got {accel_std}")
    _, B = transition_matrices(dt)
    return accel_std**2 * (B @ B.T)


def measurement_noise(position_std: float) -> FloatArray:
    """Measurement-noise covariance ``R = position_std^2 I`` (2x2)."""
    if not (np.isfinite(position_std) and position_std > 0.0):
        raise ValueError(f"position_std must be finite and > 0, got {position_std}")
    return position_std**2 * np.eye(MEAS_DIM)


# ---------------------------------------------------------------------------
# Filter steps
# ---------------------------------------------------------------------------

def _symmetrize(P: FloatArray) -> FloatArray:
    """Remove floating-point asymmetry (P is symmetric in exact arithmetic)."""
    return 0.5 * (P + P.T)


def _check_state(x: FloatArray, P: FloatArray) -> None:
    if x.shape != (STATE_DIM,) or P.shape != (STATE_DIM, STATE_DIM):
        raise ValueError(f"expected x (4,) and P (4, 4), got {x.shape} and {P.shape}")
    if not (np.all(np.isfinite(x)) and np.all(np.isfinite(P))):
        raise ValueError("state or covariance contains non-finite values")


def predict(
    x: FloatArray, P: FloatArray, u: FloatArray, dt: float, Q: FloatArray
) -> tuple[FloatArray, FloatArray]:
    """Propagate state and covariance forward by ``dt`` seconds.

    ::

        x_pred = F x + B u
        P_pred = F P F^T + Q

    Args:
        x: (4,) state at the start of the step.
        P: (4, 4) covariance at the start of the step.
        u: (2,) measured acceleration, assumed constant over the step (m/s^2).
        dt: step length in seconds (> 0).
        Q: (4, 4) process-noise covariance for this ``dt``.

    Returns:
        (x_pred, P_pred)
    """
    _check_state(x, P)
    if u.shape != (2,) or not np.all(np.isfinite(u)):
        raise ValueError("u must be a finite (2,) array")
    F, B = transition_matrices(dt)
    x_pred = F @ x + B @ u
    P_pred = _symmetrize(F @ P @ F.T + Q)
    return x_pred, P_pred


@dataclass(frozen=True)
class UpdateResult:
    """Output of one measurement update, including diagnostics.

    Attributes:
        x: (4,) corrected state.
        P: (4, 4) corrected covariance.
        innovation: (2,) residual ``z - H x_pred`` (m).
        S: (2, 2) innovation covariance ``H P_pred H^T + R`` (m^2).
        K: (4, 2) Kalman gain.
    """

    x: FloatArray
    P: FloatArray
    innovation: FloatArray
    S: FloatArray
    K: FloatArray


def update(x_pred: FloatArray, P_pred: FloatArray, z: FloatArray, R: FloatArray) -> UpdateResult:
    """Correct the predicted state with a position measurement.

    ::

        y = z - H x_pred                       innovation
        S = H P_pred H^T + R                   innovation covariance
        K = P_pred H^T S^-1                    gain   (via linear solve)
        x = x_pred + K y
        P = (I - K H) P_pred (I - K H)^T + K R K^T      (Joseph form)

    Gain via a linear solve: ``K S = P_pred H^T``. Transposing, and using
    symmetry of S and P_pred, ``S K^T = H P_pred``, so
    ``K = solve(S, H P_pred).T``. This never forms ``S^-1`` explicitly, which
    is cheaper and numerically better conditioned.
    """
    _check_state(x_pred, P_pred)
    if z.shape != (MEAS_DIM,) or not np.all(np.isfinite(z)):
        raise ValueError("z must be a finite (2,) array")
    if R.shape != (MEAS_DIM, MEAS_DIM) or not np.allclose(R, R.T):
        raise ValueError("R must be a symmetric (2, 2) array")
    if np.any(np.linalg.eigvalsh(R) <= 0.0):
        raise ValueError("R must be positive definite")

    innovation = z - H @ x_pred
    S = _symmetrize(H @ P_pred @ H.T + R)
    K = np.linalg.solve(S, H @ P_pred).T
    x = x_pred + K @ innovation
    I_KH = np.eye(STATE_DIM) - K @ H
    P = _symmetrize(I_KH @ P_pred @ I_KH.T + K @ R @ K.T)
    return UpdateResult(x=x, P=P, innovation=innovation, S=S, K=K)


# ---------------------------------------------------------------------------
# Offline replay over a full sensor stream
# ---------------------------------------------------------------------------

def _fix_indices(imu: ImuStream, fixes: PositionFixStream) -> np.ndarray:
    """Map each fix to the IMU sample with the identical timestamp.

    Timing policy: every fix must coincide exactly with an IMU sample
    time (integer-ns equality). Anything else is rejected loudly rather than
    silently snapped to a nearby sample.
    """
    idx = np.searchsorted(imu.t_ns, fixes.t_ns)
    ok = (idx < imu.t_ns.size) & (imu.t_ns[np.minimum(idx, imu.t_ns.size - 1)] == fixes.t_ns)
    if not np.all(ok):
        bad = fixes.t_ns[~ok][:5]
        raise ValueError(f"position fix timestamps not on the IMU grid (first few, ns): {bad.tolist()}")
    return idx


def run_filter(
    imu: ImuStream,
    fixes: PositionFixStream | None,
    initial: InitialEstimate,
    params: FilterConfig,
    label: str,
) -> EstimateHistory:
    """Replay a sensor stream through predict/update and record the history.

    Processing order at each IMU timestamp ``t_k``:

    1. (k > 0) **predict** from ``t_{k-1}`` to ``t_k`` using
       ``u = imu.accel[k-1]`` and ``dt = t_k - t_{k-1}``. The sample taken at
       the *start* of an interval drives that interval (zero-order hold), so
       only measurements already received are used: the filter is causal.
       Consequently the final IMU sample is never used.
    2. **update** if a fix exists at exactly ``t_k``; otherwise skip the
       update entirely - the covariance keeps the growth from prediction and
       is never reset artificially.

    ``dt`` is recomputed every step, so irregular IMU spacing is handled by
    the same equations (and Q is rebuilt for each dt).

    Args:
        imu: accelerometer stream.
        fixes: available position fixes, or ``None`` for pure dead reckoning.
        initial: initial estimate ``(x0, P0)`` valid at ``imu.t_ns[0]``.
        params: the filter's assumed noise model.
        label: name stored in the returned history.
    """
    n = imu.t_ns.size
    accel_std = float(np.hypot(params.accel_noise_std, params.model_accel_std))
    R = measurement_noise(params.position_noise_std)

    fix_at = np.full(n, -1, dtype=np.int64)  # fix_at[k] = fix index at IMU step k, or -1
    if fixes is not None and len(fixes) > 0:
        fix_at[_fix_indices(imu, fixes)] = np.arange(len(fixes))

    xs = np.empty((n, STATE_DIM))
    Ps = np.empty((n, STATE_DIM, STATE_DIM))
    updated = np.zeros(n, dtype=bool)
    innovations = np.full((n, MEAS_DIM), np.nan)
    Ss = np.full((n, MEAS_DIM, MEAS_DIM), np.nan)

    x = np.array(initial.x0, dtype=np.float64)
    P = np.array(initial.P0, dtype=np.float64)
    q_cache: dict[int, FloatArray] = {}  # Q depends only on dt; reuse for a uniform grid

    for k in range(n):
        if k > 0:
            dt_ns = int(imu.t_ns[k] - imu.t_ns[k - 1])
            dt = dt_ns / NS_PER_S
            Q = q_cache.get(dt_ns)
            if Q is None:
                Q = q_cache[dt_ns] = process_noise(dt, accel_std)
            x, P = predict(x, P, imu.accel[k - 1], dt, Q)

        j = fix_at[k]
        if j >= 0:
            res = update(x, P, fixes.position[j], R)  # type: ignore[union-attr]
            x, P = res.x, res.P
            updated[k] = True
            innovations[k] = res.innovation
            Ss[k] = res.S

        xs[k] = x
        Ps[k] = P

    return EstimateHistory(
        label=label,
        t_ns=imu.t_ns.copy(),
        x=xs,
        P=Ps,
        updated=updated,
        innovation=innovations,
        S=Ss,
    )


def run_kalman_filter(inputs: EstimatorInputs, params: FilterConfig) -> EstimateHistory:
    """B1 baseline: IMU prediction plus position-fix correction.

    Accepts only :class:`EstimatorInputs` - it has no access to ground truth.
    """
    return run_filter(inputs.imu, inputs.fixes, inputs.initial, params, label="Kalman filter")

"""Linear 2D Kalman filter (position-velocity state), from first principles.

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

This model has **no bias state**: it assumes the accelerometer error is
zero-mean white noise. See ``kalman_bias_2d`` for the bias-estimating variant.

The generic predict/update/replay code is shared with every filter variant in
``linear_kf``; this module supplies only the model matrices.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

import numpy as np

from aerotrace.config import FilterConfig
from aerotrace.estimation.linear_kf import (
    MEAS_DIM,
    UpdateResult,
    chi2_2dof_quantile,
    predict_step,
    replay,
    update_step,
)
from aerotrace.types import (
    EstimateHistory,
    EstimatorInputs,
    FloatArray,
    ImuStream,
    InitialEstimate,
    PositionFixStream,
)

__all__ = [
    "H", "MEAS_DIM", "STATE_DIM", "ConstantVelocityModel", "UpdateResult",
    "measurement_noise", "predict", "process_noise", "run_filter",
    "run_gated_kalman_filter", "run_huber_kalman_filter", "run_kalman_filter",
    "run_recovery_kalman_filter", "transition_matrices", "update",
]

STATE_DIM = 4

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


@dataclass(frozen=True)
class ConstantVelocityModel:
    """[p, v] model driven by the accelerometer; white accelerometer noise only."""

    accel_std: float
    state_dim: ClassVar[int] = STATE_DIM
    H: ClassVar[FloatArray] = H

    def matrices(self, dt: float) -> tuple[FloatArray, FloatArray, FloatArray]:
        F, B = transition_matrices(dt)
        return F, B, process_noise(dt, self.accel_std)


# ---------------------------------------------------------------------------
# Filter steps (pure functions; thin wrappers over the shared linear-KF code)
# ---------------------------------------------------------------------------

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
    """
    F, B = transition_matrices(dt)
    return predict_step(x, P, u, F, B, Q)


def update(x_pred: FloatArray, P_pred: FloatArray, z: FloatArray, R: FloatArray) -> UpdateResult:
    """Correct the predicted state with a position measurement.

    ::

        y = z - H x_pred                       innovation
        S = H P_pred H^T + R                   innovation covariance
        K = P_pred H^T S^-1                    gain   (via linear solve)
        x = x_pred + K y
        P = (I - K H) P_pred (I - K H)^T + K R K^T      (Joseph form)
    """
    return update_step(x_pred, P_pred, z, R, H)


# ---------------------------------------------------------------------------
# Offline replay
# ---------------------------------------------------------------------------

def run_filter(
    imu: ImuStream,
    fixes: PositionFixStream | None,
    initial: InitialEstimate,
    params: FilterConfig,
    label: str,
    gate_threshold: float | None = None,
    recovery_after: int | None = None,
    huber_k: float | None = None,
) -> EstimateHistory:
    """Replay a sensor stream through the [p, v] filter (see ``linear_kf.replay``).

    ``fixes=None`` gives pure dead reckoning (prediction only).
    """
    accel_std = float(np.hypot(params.accel_noise_std, params.model_accel_std))
    return replay(
        imu, fixes, initial.x0, initial.P0,
        ConstantVelocityModel(accel_std), measurement_noise(params.position_noise_std), label,
        gate_threshold=gate_threshold, recovery_after=recovery_after, huber_k=huber_k,
    )


def run_kalman_filter(inputs: EstimatorInputs, params: FilterConfig) -> EstimateHistory:
    """B1 baseline: IMU prediction plus position-fix correction.

    Accepts only :class:`EstimatorInputs` - it has no access to ground truth.
    """
    return run_filter(inputs.imu, inputs.fixes, inputs.initial, params, label="Kalman filter")


def run_gated_kalman_filter(inputs: EstimatorInputs, params: FilterConfig) -> EstimateHistory:
    """Robust classical baseline: the plain filter plus an innovation (NIS) gate.

    A fix is rejected when ``NIS = y^T S^-1 y`` exceeds the chi^2_2 quantile at
    ``params.innovation_gate_prob`` (default 0.999 -> threshold 13.8). For an
    honest filter, a good fix is wrongly rejected with probability
    ``1 - innovation_gate_prob``. Rejected fixes are treated as missing.

    Because S includes the predicted uncertainty, the gate widens
    automatically after an outage, when the prediction is less certain.

    Accepts only :class:`EstimatorInputs` - it has no access to ground truth
    or to which fixes are outliers.
    """
    return run_filter(
        inputs.imu, inputs.fixes, inputs.initial, params, label="Gated KF",
        gate_threshold=chi2_2dof_quantile(params.innovation_gate_prob),
    )


def run_recovery_kalman_filter(
    inputs: EstimatorInputs, params: FilterConfig, recovery_after: int | None = None
) -> EstimateHistory:
    """Gated filter plus lockout recovery ("reject, but notice when you are lost").

    Same gate as :func:`run_gated_kalman_filter`. When ``recovery_after``
    (default ``params.gate_recovery_after``) consecutive fixes fail the gate,
    the covariance is reset to the start-up covariance ``P0`` and that fix is
    applied. Rationale: one surprising fix is probably bad; N in a row more
    likely mean the *estimate* has drifted away, which is how gate lockout
    starts. No ground truth or outlier labels are used.
    """
    n = params.gate_recovery_after if recovery_after is None else recovery_after
    return run_filter(
        inputs.imu, inputs.fixes, inputs.initial, params, label=f"Gated KF + recovery (N={n})",
        gate_threshold=chi2_2dof_quantile(params.innovation_gate_prob), recovery_after=n,
    )


def run_huber_kalman_filter(inputs: EstimatorInputs, params: FilterConfig) -> EstimateHistory:
    """Soft down-weighting instead of a hard gate ("trust surprising fixes less").

    Each fix is applied with weight ``w = min(1, k / sqrt(NIS))``, i.e. with
    noise ``R / w``, where ``k = sqrt(chi^2_2 quantile at params.huber_prob)``.
    This is the Kalman form of Huber's robust estimator: the pull of any one
    fix on the estimate is bounded, but never zero, so the filter cannot lock
    itself out. The price is that outliers still leak in a little.
    """
    return run_filter(
        inputs.imu, inputs.fixes, inputs.initial, params, label="Huber KF",
        huber_k=float(np.sqrt(chi2_2dof_quantile(params.huber_prob))),
    )
